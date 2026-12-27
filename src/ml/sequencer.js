'use strict';

/**
 * Smooth playlist track sequencing via greedy nearest-neighbor traversal in
 * cosine-similarity space with soft artist- and album-separation penalties.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const { cosineSimilarity, genreSimilarity, norm, normalizeToken } = require('./vectors');

const DEFAULT_SAME_ARTIST_PENALTY = 0.55;
const DEFAULT_RECENT_ARTIST_PENALTY = 0.15;
const DEFAULT_SAME_ALBUM_PENALTY = 0.12;
const DEFAULT_SCORE_TIE_WEIGHT = 0.02;

/**
 * Default artist key extractor for artist separation.
 * @param {Object} track
 * @returns {string|null}
 */
function defaultArtistKey(track) {
  if (!track || typeof track !== 'object') {
    return null;
  }
  const raw =
    track.artistKey ||
    track.artist_key ||
    track.artist_mbid ||
    track.artistMbid ||
    (Array.isArray(track.artistMbids) && track.artistMbids.length > 0
      ? track.artistMbids[0]
      : null) ||
    track.artist_name ||
    track.artistName ||
    track.artist ||
    (Array.isArray(track.artists) && track.artists.length > 0
      ? track.artists[0]
      : typeof track.artists === 'string'
      ? track.artists.split(',')[0]
      : null);
  if (typeof raw !== 'string') {
    return null;
  }
  const norm = normalizeToken(raw);
  return norm.length > 0 ? norm : null;
}

/**
 * Default album key extractor for album separation.
 * @param {Object} track
 * @returns {string|null}
 */
function defaultAlbumKey(track) {
  if (!track || typeof track !== 'object') {
    return null;
  }
  const raw =
    track.albumKey ||
    track.album_key ||
    track.release_group_mbid ||
    track.releaseGroupMbid ||
    track.release_mbid ||
    track.releaseMbid ||
    track.releaseName ||
    track.album_name ||
    track.albumName ||
    track.albumTitle ||
    track.album;
  if (typeof raw !== 'string') {
    return null;
  }
  const norm = normalizeToken(raw);
  return norm.length > 0 ? norm : null;
}

/**
 * Sequence tracks for smooth sonic transitions using greedy nearest-neighbor
 * traversal by cosine similarity, starting from the highest-scoring anchor
 * track and applying soft penalties against consecutive same-artist/same-album
 * placements.
 *
 * @param {Array<Object>} tracks - Tracks with optional `score`, `vector`, and artist/album fields
 * @param {Object} [options]
 * @param {number} [options.sameArtistPenalty=0.55] - Penalty for back-to-back same artist (distance 1)
 * @param {number} [options.recentArtistPenalty=0.15] - Penalty for repeating artist at distance 2
 * @param {number} [options.sameAlbumPenalty=0.12] - Penalty for back-to-back same album
 * @param {number} [options.scoreTieWeight=0.02] - Small weight on normalized score for deterministic tie-breaking
 * @param {number} [options.anchorIndex] - Optional explicit starting track index
 * @param {function(Object): (string|null)} [options.artistKeyExtractor]
 * @param {function(Object): (string|null)} [options.albumKeyExtractor]
 * @param {function(Object): Object<string, number>} [options.vectorExtractor]
 * @param {function(Object): number} [options.scoreExtractor]
 * @returns {Array<Object>} Newly ordered array of tracks (does not mutate input)
 */
function sequenceTracks(tracks, options) {
  if (!Array.isArray(tracks) || tracks.length === 0) {
    return [];
  }
  if (tracks.length === 1) {
    return [tracks[0]];
  }

  const opts = options && typeof options === 'object' ? options : {};
  const sameArtistPenalty =
    Number.isFinite(opts.sameArtistPenalty) && opts.sameArtistPenalty >= 0
      ? opts.sameArtistPenalty
      : DEFAULT_SAME_ARTIST_PENALTY;
  const recentArtistPenalty =
    Number.isFinite(opts.recentArtistPenalty) && opts.recentArtistPenalty >= 0
      ? opts.recentArtistPenalty
      : DEFAULT_RECENT_ARTIST_PENALTY;
  const sameAlbumPenalty =
    Number.isFinite(opts.sameAlbumPenalty) && opts.sameAlbumPenalty >= 0
      ? opts.sameAlbumPenalty
      : DEFAULT_SAME_ALBUM_PENALTY;
  const scoreTieWeight =
    Number.isFinite(opts.scoreTieWeight) && opts.scoreTieWeight >= 0
      ? opts.scoreTieWeight
      : DEFAULT_SCORE_TIE_WEIGHT;

  const getArtist =
    typeof opts.artistKeyExtractor === 'function' ? opts.artistKeyExtractor : defaultArtistKey;
  const getAlbum =
    typeof opts.albumKeyExtractor === 'function' ? opts.albumKeyExtractor : defaultAlbumKey;
  const getVector =
    typeof opts.vectorExtractor === 'function'
      ? opts.vectorExtractor
      : (t) => (t && t.vector && typeof t.vector === 'object' ? t.vector : {});
  const getScore =
    typeof opts.scoreExtractor === 'function'
      ? opts.scoreExtractor
      : (t) => (t && Number.isFinite(t.score) ? t.score : 0);

  let minScore = Infinity;
  let maxScore = -Infinity;
  const entries = [];

  for (let i = 0; i < tracks.length; i++) {
    const track = tracks[i];
    if (!track || typeof track !== 'object') {
      continue;
    }
    const rawScore = getScore(track);
    const score = Number.isFinite(rawScore) ? rawScore : 0;
    if (score < minScore) {
      minScore = score;
    }
    if (score > maxScore) {
      maxScore = score;
    }
    entries.push({
      track,
      origIdx: i,
      artistKey: getArtist(track),
      albumKey: getAlbum(track),
      vector: getVector(track) || {},
      score,
      normScore: 1,
      used: false,
    });
  }

  if (entries.length <= 1) {
    return entries.map((e) => e.track);
  }

  const scoreRange = maxScore - minScore;
  if (scoreRange > 1e-12) {
    for (let i = 0; i < entries.length; i++) {
      entries[i].normScore = (entries[i].score - minScore) / scoreRange;
    }
  }

  // Pick anchor track: explicit anchorIndex if valid, else highest-scoring
  // (optionally blended with centroid similarity so mixes open on a representative track).
  const anchorCentroid =
    opts.centroid && typeof opts.centroid === 'object' && norm(opts.centroid) > 0
      ? opts.centroid
      : null;
  let anchorIdx = 0;
  if (
    Number.isFinite(opts.anchorIndex) &&
    Math.floor(opts.anchorIndex) >= 0 &&
    Math.floor(opts.anchorIndex) < entries.length
  ) {
    anchorIdx = Math.floor(opts.anchorIndex);
  } else {
    let bestAnchorScore = -Infinity;
    for (let i = 0; i < entries.length; i += 1) {
      const anchorVal = anchorCentroid
        ? 0.7 * entries[i].normScore + 0.3 * genreSimilarity(entries[i].vector, anchorCentroid)
        : entries[i].score;
      if (anchorVal > bestAnchorScore) {
        bestAnchorScore = anchorVal;
        anchorIdx = i;
      }
    }
  }

  const ordered = [entries[anchorIdx]];
  entries[anchorIdx].used = true;

  for (let step = 1; step < entries.length; step += 1) {
    const prev = ordered[ordered.length - 1];
    const prev2 = ordered.length >= 2 ? ordered[ordered.length - 2] : null;

    let bestIdx = -1;
    let bestTransition = -Infinity;

    for (let i = 0; i < entries.length; i += 1) {
      const cand = entries[i];
      if (cand.used) {
        continue;
      }

      const sim = cosineSimilarity(prev.vector, cand.vector);
      let penalty = 0;

      if (cand.artistKey) {
        if (prev.artistKey && cand.artistKey === prev.artistKey) {
          penalty += sameArtistPenalty;
        } else if (prev2 && prev2.artistKey && cand.artistKey === prev2.artistKey) {
          penalty += recentArtistPenalty;
        }
      }

      if (cand.albumKey && prev.albumKey && cand.albumKey === prev.albumKey) {
        penalty += sameAlbumPenalty;
      }

      const transitionScore = sim - penalty + scoreTieWeight * cand.normScore;

      if (bestIdx === -1 || transitionScore > bestTransition + 1e-12) {
        bestTransition = transitionScore;
        bestIdx = i;
      } else if (Math.abs(transitionScore - bestTransition) <= 1e-12) {
        const currentBest = entries[bestIdx];
        if (
          cand.score > currentBest.score ||
          (cand.score === currentBest.score && cand.origIdx < currentBest.origIdx)
        ) {
          bestTransition = transitionScore;
          bestIdx = i;
        }
      }
    }

    if (bestIdx === -1) {
      break;
    }

    entries[bestIdx].used = true;
    ordered.push(entries[bestIdx]);
  }

  // Post-pass repair: eliminate any residual back-to-back same-artist pair
  // (e.g. two remaining tracks of the same artist landing at the tail) when
  // a non-colliding swap position exists.
  for (let i = 1; i < ordered.length; i += 1) {
    const prevKey = ordered[i - 1].artistKey;
    const curKey = ordered[i].artistKey;
    if (!prevKey || !curKey || prevKey !== curKey) {
      continue;
    }
    let bestSwap = -1;
    let bestSimGain = -Infinity;
    for (let j = 1; j < ordered.length; j += 1) {
      if (j === i || j === i - 1) {
        continue;
      }
      const candKey = ordered[j].artistKey;
      if (candKey === prevKey) {
        continue;
      }
      if (i + 1 < ordered.length && ordered[i + 1].artistKey === candKey) {
        continue;
      }
      if (ordered[j - 1].artistKey === curKey) {
        continue;
      }
      if (j + 1 < ordered.length && ordered[j + 1].artistKey === curKey) {
        continue;
      }
      const simAtI = cosineSimilarity(ordered[i - 1].vector, ordered[j].vector);
      const simAtJ = cosineSimilarity(ordered[j - 1].vector, ordered[i].vector);
      const gain = simAtI + simAtJ;
      if (gain > bestSimGain) {
        bestSimGain = gain;
        bestSwap = j;
      }
    }
    if (bestSwap !== -1) {
      const tmp = ordered[i];
      ordered[i] = ordered[bestSwap];
      ordered[bestSwap] = tmp;
    }
  }

  return ordered.map((e) => e.track);
}

/**
 * Compute transition smoothness metrics for an ordered list of tracks:
 * average adjacent cosine similarity, genre similarity, optional centroid
 * alignment, and count of consecutive same-artist pairs.
 *
 * @param {Array<Object>} tracks
 * @param {Object} [options]
 * @returns {{ avgSimilarity: number, avgGenreSimilarity: number, avgCentroidSimilarity: number|null, minSimilarity: number, sameArtistTransitions: number, transitions: number }}
 */
function computeTransitionSmoothness(tracks, options) {
  if (!Array.isArray(tracks) || tracks.length < 2) {
    return {
      avgSimilarity: 0,
      avgGenreSimilarity: 0,
      avgCentroidSimilarity: null,
      minSimilarity: 0,
      sameArtistTransitions: 0,
      transitions: 0,
    };
  }
  const opts = options && typeof options === 'object' ? options : {};
  const getArtist =
    typeof opts.artistKeyExtractor === 'function' ? opts.artistKeyExtractor : defaultArtistKey;
  const getVector =
    typeof opts.vectorExtractor === 'function'
      ? opts.vectorExtractor
      : (t) => (t && t.vector && typeof t.vector === 'object' ? t.vector : {});
  const centroidVec =
    opts.centroid && typeof opts.centroid === 'object' && norm(opts.centroid) > 0
      ? opts.centroid
      : null;

  let sumSim = 0;
  let sumGenreSim = 0;
  let minSim = Infinity;
  let sameArtistTransitions = 0;
  const transitions = tracks.length - 1;

  for (let i = 0; i < transitions; i += 1) {
    const a = tracks[i];
    const b = tracks[i + 1];
    const vecA = getVector(a);
    const vecB = getVector(b);
    const sim = cosineSimilarity(vecA, vecB);
    const gSim = genreSimilarity(vecA, vecB);
    sumSim += sim;
    sumGenreSim += gSim;
    if (sim < minSim) {
      minSim = sim;
    }
    const artA = getArtist(a);
    const artB = getArtist(b);
    if (artA && artB && artA === artB) {
      sameArtistTransitions += 1;
    }
  }

  let avgCentroidSimilarity = null;
  if (centroidVec) {
    let sumC = 0;
    for (let i = 0; i < tracks.length; i += 1) {
      sumC += genreSimilarity(getVector(tracks[i]), centroidVec);
    }
    avgCentroidSimilarity = sumC / tracks.length;
  }

  return {
    avgSimilarity: sumSim / transitions,
    avgGenreSimilarity: sumGenreSim / transitions,
    avgCentroidSimilarity,
    minSimilarity: Number.isFinite(minSim) ? minSim : 0,
    sameArtistTransitions,
    transitions,
  };
}

module.exports = {
  DEFAULT_SAME_ARTIST_PENALTY,
  DEFAULT_RECENT_ARTIST_PENALTY,
  DEFAULT_SAME_ALBUM_PENALTY,
  DEFAULT_SCORE_TIE_WEIGHT,
  sequenceTracks,
  computeTransitionSmoothness,
};
