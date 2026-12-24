'use strict';

/**
 * Hybrid recommendation scoring engine for tracks, weekly albums, and deep
 * discovery albums.
 *
 * Core formula:
 *   score = alpha * cos(x, c_k)
 *         + beta  * s_cf
 *         + gamma * s_time
 *         + delta * s_cooccurrence
 *         - eta   * p_fatigue
 *         [+ albumAffinityWeight * s_album_affinity + noveltyWeight * s_novelty]
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const { cosineSimilarity } = require('./vectors');
const { getTimeSlot } = require('./sessions');

const DEFAULT_WEIGHTS = Object.freeze({
  alpha: 0.38,
  beta: 0.24,
  gamma: 0.15,
  delta: 0.23,
  eta: 0.35,
  albumAffinityWeight: 0,
  noveltyWeight: 0,
});

const ALBUM_WEEK_WEIGHTS = Object.freeze({
  alpha: 0.34,
  beta: 0.22,
  gamma: 0.10,
  delta: 0.20,
  eta: 0.30,
  albumAffinityWeight: 0.18,
  noveltyWeight: 0,
});

const DEEP_DISCOVERY_WEIGHTS = Object.freeze({
  alpha: 0.26,
  beta: 0.38,
  gamma: 0.08,
  delta: 0.18,
  eta: 0.60,
  albumAffinityWeight: 0.08,
  noveltyWeight: 0.18,
});

const DEFAULT_DEEP_DISCOVERY_MAX_FATIGUE = 0.35;

/**
 * Clamp a number into [0, 1], returning 0 for non-finite values.
 * @param {number} val
 * @returns {number}
 */
function clamp01(val) {
  if (!Number.isFinite(val)) {
    return 0;
  }
  if (val < 0) {
    return 0;
  }
  if (val > 1) {
    return 1;
  }
  return val;
}

/**
 * Safely look up a numeric value in a plain object or Map.
 * @param {Object|Map|null|undefined} map
 * @param {string|null|undefined} key
 * @returns {number|null}
 */
function lookupNumber(map, key) {
  if (!map || typeof key !== 'string' || key.length === 0) {
    return null;
  }
  let val;
  if (map instanceof Map) {
    val = map.get(key);
  } else if (typeof map === 'object' && Object.prototype.hasOwnProperty.call(map, key)) {
    val = map[key];
  } else {
    return null;
  }
  return Number.isFinite(val) ? val : null;
}

/**
 * Extract candidate entity keys for lookups in PPMI, fatigue, and affinity maps.
 * @param {Object} candidate
 * @returns {{ trackKey: string|null, albumKey: string|null, artistKey: string|null }}
 */
function extractCandidateKeys(candidate) {
  if (!candidate || typeof candidate !== 'object') {
    return { trackKey: null, albumKey: null, artistKey: null };
  }
  const trackKey =
    candidate.trackKey ||
    candidate.track_key ||
    candidate.recording_mbid ||
    candidate.recordingMbid ||
    (candidate.id !== undefined && candidate.id !== null ? String(candidate.id) : null);

  const albumKey =
    candidate.albumKey ||
    candidate.album_key ||
    candidate.release_group_mbid ||
    candidate.releaseGroupMbid ||
    candidate.release_mbid ||
    candidate.releaseMbid ||
    candidate.releaseName ||
    candidate.album_name ||
    candidate.albumName ||
    candidate.albumTitle ||
    candidate.album ||
    null;

  const artistKey =
    candidate.artistKey ||
    candidate.artist_key ||
    candidate.artist_mbid ||
    candidate.artistMbid ||
    (Array.isArray(candidate.artistMbids) && candidate.artistMbids.length > 0
      ? candidate.artistMbids[0]
      : null) ||
    candidate.artistName ||
    candidate.artist_name ||
    candidate.artist ||
    (Array.isArray(candidate.artists) && candidate.artists.length > 0
      ? candidate.artists[0]
      : typeof candidate.artists === 'string'
      ? candidate.artists.split(',')[0]
      : null);

  return {
    trackKey: typeof trackKey === 'string' && trackKey.trim() ? trackKey.trim() : null,
    albumKey: typeof albumKey === 'string' && albumKey.trim() ? albumKey.trim() : null,
    artistKey: typeof artistKey === 'string' && artistKey.trim() ? artistKey.trim() : null,
  };
}

/**
 * Compute normalized co-occurrence affinity s_cooccurrence in [0, 1] for an entity
 * key against a set of seed keys using a sparse PPMI matrix.
 *
 * Uses weighted average of top matching PPMI links, squashed smoothly via
 * `1 - exp(-rawPpmi / scale)`.
 *
 * @param {string|null} entityKey
 * @param {Object<string, Object<string, number>>|null|undefined} ppmiMatrix
 * @param {Array<string|{ key: string, weight?: number }>|Object<string, number>|null|undefined} seedKeys
 * @param {number} [scale=2.0]
 * @returns {number}
 */
function computeCooccurrenceScore(entityKey, ppmiMatrix, seedKeys, scale) {
  if (!entityKey || !ppmiMatrix || typeof ppmiMatrix !== 'object' || !seedKeys) {
    return 0;
  }
  const row = Object.prototype.hasOwnProperty.call(ppmiMatrix, entityKey)
    ? ppmiMatrix[entityKey]
    : null;
  if (!row || typeof row !== 'object') {
    return 0;
  }

  const denomScale = Number.isFinite(scale) && scale > 0 ? scale : 2.0;
  const pairs = [];

  if (Array.isArray(seedKeys)) {
    for (let i = 0; i < seedKeys.length; i++) {
      const entry = seedKeys[i];
      if (typeof entry === 'string') {
        pairs.push({ key: entry, weight: 1 });
      } else if (entry && typeof entry === 'object' && typeof entry.key === 'string') {
        const w = Number.isFinite(entry.weight) && entry.weight > 0 ? entry.weight : 1;
        pairs.push({ key: entry.key, weight: w });
      }
    }
  } else if (typeof seedKeys === 'object') {
    const keys = Object.keys(seedKeys);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const w = seedKeys[k];
      if (Number.isFinite(w) && w > 0) {
        pairs.push({ key: k, weight: w });
      }
    }
  }

  if (pairs.length === 0) {
    return 0;
  }

  let weightedSum = 0;
  let weightTotal = 0;
  let maxPpmi = 0;

  for (let i = 0; i < pairs.length; i++) {
    const { key, weight } = pairs[i];
    if (key === entityKey) {
      continue;
    }
    const ppmiVal = Object.prototype.hasOwnProperty.call(row, key) ? row[key] : 0;
    if (Number.isFinite(ppmiVal) && ppmiVal > 0) {
      weightedSum += ppmiVal * weight;
      weightTotal += weight;
      if (ppmiVal > maxPpmi) {
        maxPpmi = ppmiVal;
      }
    }
  }

  if (weightTotal <= 0) {
    return 0;
  }

  // Blend mean matched PPMI with strongest link so a tight session pair shines through.
  const meanPpmi = weightedSum / weightTotal;
  const blended = 0.6 * meanPpmi + 0.4 * maxPpmi;
  return clamp01(1 - Math.exp(-blended / denomScale));
}

/**
 * Resolve the circadian vector from context (direct vector, or profile + slot/hour).
 * @param {Object} context
 * @returns {Object<string, number>|null}
 */
function resolveCircadianVector(context) {
  if (!context || typeof context !== 'object') {
    return null;
  }
  if (context.circadianVector && typeof context.circadianVector === 'object') {
    return context.circadianVector;
  }
  if (context.circadianProfile && typeof context.circadianProfile === 'object') {
    const slot =
      typeof context.timeSlot === 'string' && context.timeSlot
        ? context.timeSlot
        : Number.isFinite(context.hour)
        ? getTimeSlot(context.hour)
        : null;
    if (slot && Object.prototype.hasOwnProperty.call(context.circadianProfile, slot)) {
      return context.circadianProfile[slot] || null;
    }
  }
  return null;
}

/**
 * Resolve content similarity cos(x, c_k) against either a single centroid or
 * the best-matching centroid in an array of centroids.
 * @param {Object<string, number>|null|undefined} vector
 * @param {Object} context
 * @returns {number}
 */
function resolveContentSimilarity(vector, context) {
  if (!vector || typeof vector !== 'object' || !context) {
    return 0;
  }
  if (context.centroid && typeof context.centroid === 'object') {
    return clamp01(cosineSimilarity(vector, context.centroid));
  }
  if (Array.isArray(context.centroids) && context.centroids.length > 0) {
    let best = 0;
    for (let i = 0; i < context.centroids.length; i++) {
      const c = context.centroids[i];
      if (!c || typeof c !== 'object') {
        continue;
      }
      const cVec = c.centroid && typeof c.centroid === 'object' ? c.centroid : c;
      const sim = cosineSimilarity(vector, cVec);
      if (sim > best) {
        best = sim;
      }
    }
    return clamp01(best);
  }
  return 0;
}

/**
 * Merge caller weights onto a base weight table, guarding against NaN/invalid inputs.
 * @param {Object} base
 * @param {Object|null|undefined} overrides
 * @returns {Object}
 */
function mergeWeights(base, overrides) {
  const w = {
    alpha: base.alpha,
    beta: base.beta,
    gamma: base.gamma,
    delta: base.delta,
    eta: base.eta,
    albumAffinityWeight: base.albumAffinityWeight,
    noveltyWeight: base.noveltyWeight,
  };
  if (!overrides || typeof overrides !== 'object') {
    return w;
  }
  const keys = Object.keys(w);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (Number.isFinite(overrides[k]) && overrides[k] >= 0) {
      w[k] = overrides[k];
    }
  }
  return w;
}

/**
 * Score a single candidate track or album with the hybrid scoring model.
 *
 * @param {Object} candidate
 * @param {Object} [context]
 * @param {Object} [weights]
 * @returns {{
 *   score: number,
 *   components: {
 *     content: number,
 *     cf: number,
 *     time: number,
 *     cooccurrence: number,
 *     fatigue: number,
 *     albumAffinity: number,
 *     novelty: number
 *   }
 * }}
 */
function scoreCandidate(candidate, context, weights) {
  const cand = candidate && typeof candidate === 'object' ? candidate : {};
  const ctx = context && typeof context === 'object' ? context : {};
  const w = mergeWeights(DEFAULT_WEIGHTS, weights);
  const keys = extractCandidateKeys(cand);
  const isAlbum = Boolean(ctx.isAlbum);

  // 1. Content / cluster centroid similarity: cos(x, c_k)
  let content = 0;
  if (Number.isFinite(cand.contentScore)) {
    content = clamp01(cand.contentScore);
  } else {
    content = resolveContentSimilarity(cand.vector, ctx);
  }

  // 2. Collaborative filtering signal: s_cf
  let cf = 0;
  if (Number.isFinite(cand.cfScore)) {
    cf = clamp01(cand.cfScore);
  } else if (Number.isFinite(cand.s_cf)) {
    cf = clamp01(cand.s_cf);
  }

  // 3. Circadian time-slot affinity: s_time
  let time = 0;
  if (Number.isFinite(cand.timeScore)) {
    time = clamp01(cand.timeScore);
  } else if (Number.isFinite(cand.s_time)) {
    time = clamp01(cand.s_time);
  } else {
    const circadianVec = resolveCircadianVector(ctx);
    if (circadianVec && cand.vector) {
      time = clamp01(cosineSimilarity(cand.vector, circadianVec));
    }
  }

  // 4. Session co-occurrence PPMI score: s_cooccurrence
  let cooccurrence = 0;
  if (Number.isFinite(cand.cooccurrenceScore)) {
    cooccurrence = clamp01(cand.cooccurrenceScore);
  } else if (Number.isFinite(cand.s_cooccurrence)) {
    cooccurrence = clamp01(cand.s_cooccurrence);
  } else if (ctx.ppmiMatrix && ctx.seedKeys) {
    const primaryKey = isAlbum
      ? keys.albumKey || keys.artistKey
      : keys.artistKey || keys.albumKey;
    const secondaryKey = isAlbum ? keys.artistKey : keys.albumKey;
    cooccurrence = computeCooccurrenceScore(primaryKey, ctx.ppmiMatrix, ctx.seedKeys, ctx.ppmiScale);
    if (cooccurrence === 0 && secondaryKey && secondaryKey !== primaryKey) {
      cooccurrence = computeCooccurrenceScore(
        secondaryKey,
        ctx.ppmiMatrix,
        ctx.seedKeys,
        ctx.ppmiScale
      );
    }
  }

  // 5. Recency fatigue penalty: p_fatigue in [0, 1]
  let fatigue = 0;
  if (Number.isFinite(cand.fatigue)) {
    fatigue = clamp01(cand.fatigue);
  } else if (Number.isFinite(cand.p_fatigue)) {
    fatigue = clamp01(cand.p_fatigue);
  } else if (ctx.fatigueScores && typeof ctx.fatigueScores === 'object') {
    const fTracks = ctx.fatigueScores.tracks;
    const fAlbums = ctx.fatigueScores.albums;
    const fArtists = ctx.fatigueScores.artists;

    if (isAlbum) {
      const albF = lookupNumber(fAlbums, keys.albumKey);
      const artF = lookupNumber(fArtists, keys.artistKey);
      if (albF !== null) {
        fatigue = clamp01(albF);
      } else if (artF !== null) {
        fatigue = clamp01(0.5 * artF);
      }
    } else {
      const trkF = lookupNumber(fTracks, keys.trackKey);
      const albF = lookupNumber(fAlbums, keys.albumKey);
      const artF = lookupNumber(fArtists, keys.artistKey);
      let combined = 0;
      if (trkF !== null) {
        combined = Math.max(combined, trkF);
      }
      if (albF !== null) {
        combined = Math.max(combined, 0.5 * albF);
      }
      if (artF !== null) {
        combined = Math.max(combined, 0.25 * artF);
      }
      fatigue = clamp01(combined);
    }
  }

  // 6. Full-album affinity boost (used primarily for album shelves)
  let albumAffinity = 0;
  if (Number.isFinite(cand.albumAffinity)) {
    albumAffinity = clamp01(cand.albumAffinity);
  } else if (ctx.albumAffinity && keys.albumKey) {
    const rawAff = lookupNumber(ctx.albumAffinity, keys.albumKey);
    if (rawAff !== null) {
      albumAffinity = clamp01(rawAff);
    }
  }

  // 7. Novelty score (used in deep discovery mode)
  let novelty = 0;
  if (Number.isFinite(cand.novelty)) {
    novelty = clamp01(cand.novelty);
  } else if (Number.isFinite(cand.playCount) && cand.playCount >= 0) {
    novelty = clamp01(Math.exp(-0.35 * cand.playCount));
  } else if (Number.isFinite(cand.listenCount) && cand.listenCount >= 0) {
    novelty = clamp01(Math.exp(-0.35 * cand.listenCount));
  } else if (cand.isNovel === true) {
    novelty = 1;
  } else if (w.noveltyWeight > 0) {
    novelty = clamp01(1 - fatigue);
  }

  const rawScore =
    w.alpha * content +
    w.beta * cf +
    w.gamma * time +
    w.delta * cooccurrence +
    w.albumAffinityWeight * albumAffinity +
    w.noveltyWeight * novelty -
    w.eta * fatigue;

  const score = Number.isFinite(rawScore) ? rawScore : 0;

  return {
    score,
    components: {
      content,
      cf,
      time,
      cooccurrence,
      fatigue,
      albumAffinity,
      novelty,
    },
  };
}

/**
 * Deterministic descending sort by score with stable id/index tie-breaking.
 * @param {Array<{ item: Object, score: number, idx: number }>} entries
 * @returns {Array<Object>}
 */
function sortScoredEntries(entries) {
  entries.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score;
    }
    const idA = a.item && a.item.id !== undefined ? String(a.item.id) : '';
    const idB = b.item && b.item.id !== undefined ? String(b.item.id) : '';
    if (idA !== idB) {
      return idA < idB ? -1 : 1;
    }
    return a.idx - b.idx;
  });
  return entries.map((e) => e.item);
}

/**
 * Score track candidates for a specific taste cluster centroid.
 *
 * @param {Array<Object>} candidates
 * @param {Object<string, number>} clusterCentroid
 * @param {Object} [context]
 * @param {Object} [weights]
 * @returns {Array<Object>} New sorted array of candidates augmented with `score` and `components`
 */
function scoreCandidatesForCluster(candidates, clusterCentroid, context, weights) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return [];
  }
  const ctx = Object.assign({}, context && typeof context === 'object' ? context : {}, {
    centroid: clusterCentroid || {},
    isAlbum: false,
  });

  // Gently modulate alpha/beta with explorationWeight if caller didn't override them.
  let baseWeights = Object.assign({}, DEFAULT_WEIGHTS);
  if (Number.isFinite(ctx.explorationWeight)) {
    const exp = clamp01(ctx.explorationWeight);
    // Centered around 0.3 default exploration: higher exploration shifts weight from content to CF.
    const shift = (exp - 0.3) * 0.2;
    baseWeights.alpha = Math.max(0.1, DEFAULT_WEIGHTS.alpha - shift);
    baseWeights.beta = Math.max(0.05, DEFAULT_WEIGHTS.beta + shift);
  }
  const effectiveWeights = mergeWeights(baseWeights, weights);

  const entries = [];
  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    if (!cand || typeof cand !== 'object') {
      continue;
    }
    const result = scoreCandidate(cand, ctx, effectiveWeights);
    entries.push({
      item: Object.assign({}, cand, {
        score: result.score,
        components: result.components,
      }),
      score: result.score,
      idx: i,
    });
  }

  return sortScoredEntries(entries);
}

/**
 * Score album candidates for "Albums of the Week", combining taste-cluster
 * alignment, CF/session signals, full-album listening affinity boost, and
 * recency fatigue penalties.
 *
 * @param {Array<Object>} albums
 * @param {Object} [context]
 * @param {Object} [weights]
 * @returns {Array<Object>} New sorted array of albums augmented with `score` and `components`
 */
function scoreAlbumsForWeek(albums, context, weights) {
  if (!Array.isArray(albums) || albums.length === 0) {
    return [];
  }
  const ctx = Object.assign({}, context && typeof context === 'object' ? context : {}, {
    isAlbum: true,
  });
  const effectiveWeights = mergeWeights(ALBUM_WEEK_WEIGHTS, weights);
  const maxFatigue =
    Number.isFinite(ctx.maxFatigue) && ctx.maxFatigue >= 0 ? ctx.maxFatigue : null;

  const entries = [];
  for (let i = 0; i < albums.length; i++) {
    const alb = albums[i];
    if (!alb || typeof alb !== 'object') {
      continue;
    }
    const result = scoreCandidate(alb, ctx, effectiveWeights);
    if (maxFatigue !== null && result.components.fatigue > maxFatigue) {
      continue;
    }
    entries.push({
      item: Object.assign({}, alb, {
        score: result.score,
        components: result.components,
      }),
      score: result.score,
      idx: i,
    });
  }

  return sortScoredEntries(entries);
}

/**
 * Score album candidates for "Deep Discovery" mode: prioritizes collaborative
 * filtering and novelty over familiarity and strictly excludes fatigued or
 * recently overplayed albums.
 *
 * @param {Array<Object>} albums
 * @param {Object} [context]
 * @param {number} [context.maxFatigue=0.35] - Fatigue threshold above which albums are excluded
 * @param {number} [context.maxKnownPlays] - Optional play-count ceiling for strict discovery
 * @param {Object} [weights]
 * @returns {Array<Object>} New sorted array of discovery albums with `score` and `components`
 */
function scoreAlbumsDeepDiscovery(albums, context, weights) {
  if (!Array.isArray(albums) || albums.length === 0) {
    return [];
  }
  const ctx = Object.assign({}, context && typeof context === 'object' ? context : {}, {
    isAlbum: true,
  });
  const effectiveWeights = mergeWeights(DEEP_DISCOVERY_WEIGHTS, weights);
  const maxFatigue =
    Number.isFinite(ctx.maxFatigue) && ctx.maxFatigue >= 0
      ? ctx.maxFatigue
      : DEFAULT_DEEP_DISCOVERY_MAX_FATIGUE;
  const maxKnownPlays =
    Number.isFinite(ctx.maxKnownPlays) && ctx.maxKnownPlays >= 0
      ? ctx.maxKnownPlays
      : null;

  const entries = [];
  for (let i = 0; i < albums.length; i++) {
    const alb = albums[i];
    if (!alb || typeof alb !== 'object') {
      continue;
    }
    if (alb.isRecentlyPlayed === true) {
      continue;
    }
    if (maxKnownPlays !== null) {
      const plays = Number.isFinite(alb.playCount)
        ? alb.playCount
        : Number.isFinite(alb.listenCount)
        ? alb.listenCount
        : 0;
      if (plays > maxKnownPlays) {
        continue;
      }
    }
    const result = scoreCandidate(alb, ctx, effectiveWeights);
    if (result.components.fatigue > maxFatigue) {
      continue;
    }
    entries.push({
      item: Object.assign({}, alb, {
        score: result.score,
        components: result.components,
      }),
      score: result.score,
      idx: i,
    });
  }

  return sortScoredEntries(entries);
}

module.exports = {
  DEFAULT_WEIGHTS,
  ALBUM_WEEK_WEIGHTS,
  DEEP_DISCOVERY_WEIGHTS,
  DEFAULT_DEEP_DISCOVERY_MAX_FATIGUE,
  computeCooccurrenceScore,
  scoreCandidate,
  scoreCandidatesForCluster,
  scoreAlbumsForWeek,
  scoreAlbumsDeepDiscovery,
};
