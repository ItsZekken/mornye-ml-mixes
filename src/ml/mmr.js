'use strict';

/**
 * Coherence-preserving Maximal Marginal Relevance (MMR) reranking with
 * within-genre diversity control, optional anchor-similarity guard,
 * thresholded redundancy penalty, per-artist caps, and id/album/artist deduplication.
 *
 * Objective at each greedy step:
 *   redundancy(i) = min(1, thresholdedSim(maxSimToSelected, redundancyFloor) + artistSpread + albumSpread)
 *   MMR(i)        = lambda * normScore(i) - (1 - lambda) * redundancy(i)
 * where lambda = clamp(1 - 0.45 * explorationWeight, minLambda, maxLambda)
 * with defaults minLambda = 0.55, maxLambda = 0.92, redundancyFloor = 0.65.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const { cosineSimilarity, genreSimilarity, norm, normalizeToken } = require('./vectors');

const DEFAULT_EXPLORATION_WEIGHT = 0.3;
const DEFAULT_MAX_PER_ARTIST = 2;
const MIN_LAMBDA = 0.55;
const MAX_LAMBDA = 0.92;
const DEFAULT_REDUNDANCY_FLOOR = 0.65;
const DEFAULT_MIN_ANCHOR_SIMILARITY = 0.3;

/**
 * Default artist key extractor for artist capping and deduplication.
 * @param {Object} item
 * @returns {string|null}
 */
function defaultArtistKey(item) {
  if (!item || typeof item !== 'object') {
    return null;
  }
  const raw =
    item.artistKey ||
    item.artist_key ||
    item.artist_mbid ||
    item.artistMbid ||
    (Array.isArray(item.artistMbids) && item.artistMbids.length > 0
      ? item.artistMbids[0]
      : null) ||
    item.artist_name ||
    item.artistName ||
    item.artist ||
    (Array.isArray(item.artists) && item.artists.length > 0
      ? item.artists[0]
      : typeof item.artists === 'string'
      ? item.artists.split(',')[0]
      : null);
  if (typeof raw !== 'string') {
    return null;
  }
  const normalized = normalizeToken(raw);
  return normalized.length > 0 ? normalized : null;
}

/**
 * Default album key extractor for album deduplication.
 * @param {Object} item
 * @returns {string|null}
 */
function defaultAlbumKey(item) {
  if (!item || typeof item !== 'object') {
    return null;
  }
  const raw =
    item.albumKey ||
    item.album_key ||
    item.release_group_mbid ||
    item.releaseGroupMbid ||
    item.release_mbid ||
    item.releaseMbid ||
    item.releaseName ||
    item.album_name ||
    item.albumName ||
    item.albumTitle ||
    item.album;
  if (typeof raw !== 'string') {
    return null;
  }
  const normalized = normalizeToken(raw);
  return normalized.length > 0 ? normalized : null;
}

/**
 * Default item ID extractor for id deduplication.
 * @param {Object} item
 * @returns {string|null}
 */
function defaultIdKey(item) {
  if (!item || typeof item !== 'object') {
    return null;
  }
  const raw =
    item.id !== undefined && item.id !== null
      ? item.id
      : item.trackKey || item.track_key || item.recording_mbid || item.albumKey || item.album_key;
  if (raw === undefined || raw === null) {
    return null;
  }
  const str = String(raw).trim();
  return str.length > 0 ? str : null;
}

/**
 * Compute clamped lambda_mmr from options (`lambda` or `explorationWeight`).
 * Default range [0.55, 0.92] keeps cluster relevance anchored even at high exploration.
 * @param {Object} opts
 * @returns {number}
 */
function resolveMmrLambda(opts) {
  const minL = Number.isFinite(opts.minLambda) ? opts.minLambda : MIN_LAMBDA;
  const maxL = Number.isFinite(opts.maxLambda) ? opts.maxLambda : MAX_LAMBDA;
  let raw;
  if (Number.isFinite(opts.lambda)) {
    raw = opts.lambda;
  } else {
    const exploration = Number.isFinite(opts.explorationWeight)
      ? opts.explorationWeight
      : DEFAULT_EXPLORATION_WEIGHT;
    raw = 1 - 0.45 * exploration;
  }
  if (!Number.isFinite(raw)) {
    raw = 1 - 0.45 * DEFAULT_EXPLORATION_WEIGHT;
  }
  if (raw < minL) {
    return minL;
  }
  if (raw > maxL) {
    return maxL;
  }
  return raw;
}

/**
 * Rerank scored candidates using coherence-preserving Maximal Marginal Relevance (MMR).
 *
 * @param {Array<Object>} candidates - Scored items (each having `score`, optional `vector`, artist/album fields)
 * @param {Object} [options]
 * @param {number} [options.explorationWeight=0.3] - Controls within-genre diversity vs relevance
 * @param {number} [options.lambda] - Optional direct override for lambda_mmr
 * @param {number} [options.minLambda=0.55] - Floor for lambda_mmr
 * @param {number} [options.maxLambda=0.92] - Ceiling for lambda_mmr
 * @param {number} [options.redundancyFloor=0.65] - Cosine similarity threshold below which redundancy penalty is 0
 * @param {Object<string, number>} [options.anchorVector] - Optional cluster centroid guard
 * @param {number} [options.minAnchorSimilarity=0.30] - Minimum genreSimilarity to anchorVector
 * @param {number} [options.limit] - Maximum number of items to select (defaults to candidates.length)
 * @param {number} [options.maxPerArtist=2] - Max items allowed per artist (<= 0 or Infinity disables cap)
 * @param {boolean} [options.dedupeArtist=false] - If true, enforces at most 1 item per artist
 * @param {boolean} [options.dedupeAlbum=false] - If true, enforces at most 1 item per album
 * @param {boolean} [options.dedupeId=true] - If true, prevents duplicate item IDs
 * @param {boolean} [options.normalizeScores=true] - Normalize scores into [0, 1] before MMR
 * @param {function(Object): (string|null)} [options.artistKeyExtractor]
 * @param {function(Object): (string|null)} [options.albumKeyExtractor]
 * @param {function(Object): Object<string, number>} [options.vectorExtractor]
 * @param {function(Object): number} [options.scoreExtractor]
 * @returns {Array<Object>} Selected candidates in MMR order (does not mutate input)
 */
function mmrRerank(candidates, options) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return [];
  }

  const opts = options && typeof options === 'object' ? options : {};
  const limit =
    opts.limit !== undefined && opts.limit !== null
      ? Number.isFinite(opts.limit)
        ? Math.floor(opts.limit)
        : candidates.length
      : candidates.length;

  if (limit <= 0) {
    return [];
  }

  const lambda = resolveMmrLambda(opts);
  const redundancyFloor =
    Number.isFinite(opts.redundancyFloor) && opts.redundancyFloor >= 0 && opts.redundancyFloor < 1
      ? opts.redundancyFloor
      : DEFAULT_REDUNDANCY_FLOOR;
  const anchorVector =
    opts.anchorVector && typeof opts.anchorVector === 'object' && norm(opts.anchorVector) > 0
      ? opts.anchorVector
      : null;
  const minAnchorSimilarity =
    Number.isFinite(opts.minAnchorSimilarity) && opts.minAnchorSimilarity >= 0
      ? opts.minAnchorSimilarity
      : DEFAULT_MIN_ANCHOR_SIMILARITY;
  const dedupeArtist = Boolean(opts.dedupeArtist);
  const dedupeAlbum = Boolean(opts.dedupeAlbum);
  const dedupeId = opts.dedupeId !== false;
  const normalizeScores = opts.normalizeScores !== false;

  let maxPerArtist = DEFAULT_MAX_PER_ARTIST;
  if (dedupeArtist) {
    maxPerArtist = 1;
  } else if (opts.maxPerArtist !== undefined && opts.maxPerArtist !== null) {
    if (opts.maxPerArtist === Infinity || opts.maxPerArtist <= 0) {
      maxPerArtist = Infinity;
    } else if (Number.isFinite(opts.maxPerArtist)) {
      maxPerArtist = Math.floor(opts.maxPerArtist);
    }
  }

  const getArtist =
    typeof opts.artistKeyExtractor === 'function' ? opts.artistKeyExtractor : defaultArtistKey;
  const getAlbum =
    typeof opts.albumKeyExtractor === 'function' ? opts.albumKeyExtractor : defaultAlbumKey;
  const getVector =
    typeof opts.vectorExtractor === 'function'
      ? opts.vectorExtractor
      : (item) => (item && item.vector && typeof item.vector === 'object' ? item.vector : {});
  const getScore =
    typeof opts.scoreExtractor === 'function'
      ? opts.scoreExtractor
      : (item) => (item && Number.isFinite(item.score) ? item.score : 0);

  // Build normalized working entries without mutating input objects.
  const entries = [];
  let minScore = Infinity;
  let maxScore = -Infinity;

  for (let i = 0; i < candidates.length; i += 1) {
    const item = candidates[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const vec = getVector(item) || {};
    // Defense-in-depth anchor similarity guard
    if (anchorVector && minAnchorSimilarity > 0) {
      if (norm(vec) <= 0 || genreSimilarity(vec, anchorVector) < minAnchorSimilarity) {
        continue;
      }
    }

    const rawScore = getScore(item);
    const score = Number.isFinite(rawScore) ? rawScore : 0;
    if (score < minScore) {
      minScore = score;
    }
    if (score > maxScore) {
      maxScore = score;
    }
    entries.push({
      item,
      origIdx: i,
      idKey: defaultIdKey(item),
      artistKey: getArtist(item),
      albumKey: getAlbum(item),
      vector: vec,
      rawScore: score,
      normScore: score,
      maxSimToSelected: 0,
      selected: false,
    });
  }

  if (entries.length === 0) {
    return [];
  }

  // Ratio-preserving normalization for non-negative scores prevents stretching
  // tiny score differences or artificially inflating low-scoring fringe candidates.
  if (normalizeScores) {
    if (minScore >= 0 && maxScore > 1e-12) {
      for (let i = 0; i < entries.length; i += 1) {
        entries[i].normScore = entries[i].rawScore / maxScore;
      }
    } else {
      const range = maxScore - minScore;
      if (range > 1e-12) {
        for (let i = 0; i < entries.length; i += 1) {
          entries[i].normScore = (entries[i].rawScore - minScore) / range;
        }
      } else {
        for (let i = 0; i < entries.length; i += 1) {
          entries[i].normScore = 1;
        }
      }
    }
  }

  const selected = [];
  const artistCounts = new Map();
  const seenAlbums = new Set();
  const seenIds = new Set();
  const targetCount = Math.min(limit, entries.length);
  const redundancySpan = Math.max(1e-9, 1 - redundancyFloor);

  function isEligible(entry) {
    if (entry.selected) {
      return false;
    }
    if (dedupeId && entry.idKey && seenIds.has(entry.idKey)) {
      return false;
    }
    if (dedupeAlbum && entry.albumKey && seenAlbums.has(entry.albumKey)) {
      return false;
    }
    if (maxPerArtist !== Infinity && entry.artistKey) {
      const count = artistCounts.get(entry.artistKey) || 0;
      if (count >= maxPerArtist) {
        return false;
      }
    }
    return true;
  }

  for (let step = 0; step < targetCount; step += 1) {
    let bestIdx = -1;
    let bestObjective = -Infinity;

    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (!isEligible(e)) {
        continue;
      }

      let objective;
      if (step === 0) {
        objective = e.normScore;
      } else {
        const rawRedundancy =
          e.maxSimToSelected > redundancyFloor
            ? (e.maxSimToSelected - redundancyFloor) / redundancySpan
            : 0;
        const artistSpread = e.artistKey && (artistCounts.get(e.artistKey) || 0) > 0 ? 0.25 : 0;
        const albumSpread = e.albumKey && seenAlbums.has(e.albumKey) ? 0.15 : 0;
        const redundancy = Math.min(1, rawRedundancy + artistSpread + albumSpread);
        objective = lambda * e.normScore - (1 - lambda) * redundancy;
      }

      if (bestIdx === -1 || objective > bestObjective + 1e-12) {
        bestObjective = objective;
        bestIdx = i;
      } else if (Math.abs(objective - bestObjective) <= 1e-12) {
        const currentBest = entries[bestIdx];
        if (
          e.rawScore > currentBest.rawScore ||
          (e.rawScore === currentBest.rawScore && e.origIdx < currentBest.origIdx)
        ) {
          bestObjective = objective;
          bestIdx = i;
        }
      }
    }

    if (bestIdx === -1) {
      break;
    }

    const chosen = entries[bestIdx];
    chosen.selected = true;
    selected.push(chosen.item);

    if (chosen.idKey) {
      seenIds.add(chosen.idKey);
    }
    if (chosen.albumKey) {
      seenAlbums.add(chosen.albumKey);
    }
    if (chosen.artistKey) {
      artistCounts.set(chosen.artistKey, (artistCounts.get(chosen.artistKey) || 0) + 1);
    }

    // Incrementally update max cosine similarity to selected set for remaining items.
    if (selected.length < targetCount) {
      const chosenVec = chosen.vector;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (e.selected) {
          continue;
        }
        const sim = Math.max(0, cosineSimilarity(e.vector, chosenVec));
        if (sim > e.maxSimToSelected) {
          e.maxSimToSelected = sim;
        }
      }
    }
  }

  return selected;
}

module.exports = {
  DEFAULT_EXPLORATION_WEIGHT,
  DEFAULT_MAX_PER_ARTIST,
  MIN_LAMBDA,
  MAX_LAMBDA,
  DEFAULT_REDUNDANCY_FLOOR,
  DEFAULT_MIN_ANCHOR_SIMILARITY,
  resolveMmrLambda,
  mmrRerank,
};
