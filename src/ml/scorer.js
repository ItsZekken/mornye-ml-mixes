'use strict';

/**
 * Coherence-gated hybrid recommendation scoring engine for tracks, weekly
 * albums, and deep discovery albums.
 *
 * Core gated formula (cluster mixes):
 *   contentGate = clamp01(content^0.75)
 *   score = alpha * content
 *         + contentGate * (beta * s_cf + gamma * s_time + delta * s_cooccurrence)
 *         + contentGate * (albumAffinityWeight * s_album_affinity + noveltyWeight * s_novelty)
 *         - boundedFatigue(eta * p_fatigue, alpha * content)
 *
 * Hard purity gate: `scoreCandidatesForCluster` rejects any candidate with an
 * empty vector or `genreSimilarity(x, centroid) < minContentSimilarity` (0.30).
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const { cosineSimilarity, genreSimilarity, norm } = require('./vectors');
const { getTimeSlot, buildTrackSignatureKey } = require('./sessions');

const DEFAULT_MIN_CONTENT_SIMILARITY = 0.3;
const DEFAULT_ALBUM_MIN_CONTENT_SIMILARITY = 0.2;

const DEFAULT_WEIGHTS = Object.freeze({
  alpha: 0.52,
  beta: 0.22,
  gamma: 0.0,
  delta: 0.16,
  eta: 0.25,
  albumAffinityWeight: 0,
  noveltyWeight: 0,
});

const ALBUM_WEEK_WEIGHTS = Object.freeze({
  alpha: 0.44,
  beta: 0.20,
  gamma: 0.0,
  delta: 0.16,
  eta: 0.24,
  albumAffinityWeight: 0.18,
  noveltyWeight: 0,
});

const DEEP_DISCOVERY_WEIGHTS = Object.freeze({
  alpha: 0.36,
  beta: 0.30,
  gamma: 0.0,
  delta: 0.14,
  eta: 0.45,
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
 * @returns {{ trackKey: string|null, trackSig: string|null, albumKey: string|null, artistKey: string|null }}
 */
function extractCandidateKeys(candidate) {
  if (!candidate || typeof candidate !== 'object') {
    return { trackKey: null, trackSig: null, albumKey: null, artistKey: null };
  }
  const trackKey =
    candidate.trackKey ||
    candidate.track_key ||
    candidate.recording_mbid ||
    candidate.recordingMbid ||
    (candidate.id !== undefined && candidate.id !== null ? String(candidate.id) : null);

  const trackSig =
    (typeof candidate.trackSig === 'string' && candidate.trackSig.trim()) ||
    buildTrackSignatureKey(candidate);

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
    trackSig: typeof trackSig === 'string' && trackSig.trim() ? trackSig.trim() : null,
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
    for (let i = 0; i < seedKeys.length; i += 1) {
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
    for (let i = 0; i < keys.length; i += 1) {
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

  for (let i = 0; i < pairs.length; i += 1) {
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
 * Resolve content similarity (both full cosine and pure genreSimilarity) against
 * either a single centroid or the best-matching centroid in an array of centroids.
 * @param {Object<string, number>|null|undefined} vector
 * @param {Object} context
 * @returns {{ content: number, genreSim: number }}
 */
function resolveContentSimilarity(vector, context) {
  if (!vector || typeof vector !== 'object' || norm(vector) <= 0 || !context) {
    return { content: 0, genreSim: 0 };
  }
  const simFn = context.useGenreSimilarity === false ? cosineSimilarity : genreSimilarity;

  if (context.centroid && typeof context.centroid === 'object') {
    const full = clamp01(cosineSimilarity(vector, context.centroid));
    const gSim = clamp01(simFn(vector, context.centroid));
    // Blend 80% genre-pure similarity + 20% full similarity (which includes subtle era/audio)
    const content = gSim > 0 ? clamp01(0.8 * gSim + 0.2 * full) : 0;
    return { content, genreSim: gSim };
  }
  if (Array.isArray(context.centroids) && context.centroids.length > 0) {
    let bestContent = 0;
    let bestGenre = 0;
    for (let i = 0; i < context.centroids.length; i += 1) {
      const c = context.centroids[i];
      if (!c || typeof c !== 'object') {
        continue;
      }
      const cVec = c.centroid && typeof c.centroid === 'object' ? c.centroid : c;
      const gSim = clamp01(simFn(vector, cVec));
      const full = clamp01(cosineSimilarity(vector, cVec));
      const content = gSim > 0 ? clamp01(0.8 * gSim + 0.2 * full) : 0;
      if (gSim > bestGenre || (gSim === bestGenre && content > bestContent)) {
        bestGenre = gSim;
        bestContent = content;
      }
    }
    return { content: bestContent, genreSim: bestGenre };
  }
  return { content: 0, genreSim: 0 };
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
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (Number.isFinite(overrides[k]) && overrides[k] >= 0) {
      w[k] = overrides[k];
    }
  }
  return w;
}

/**
 * Score a single candidate track or album with the coherence-gated hybrid model.
 *
 * @param {Object} candidate
 * @param {Object} [context]
 * @param {boolean} [context.useCircadian=false] - Explicitly enable circadian time scoring
 * @param {boolean} [context.gateSecondary=true] - Gate secondary signals by content alignment
 * @param {boolean} [context.boundFatigue=true] - Cap fatigue deduction relative to content score
 * @param {Object} [weights]
 * @returns {{
 *   score: number,
 *   components: {
 *     content: number,
 *     genreSimilarity: number,
 *     contentGate: number,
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
  const gateSecondary = ctx.gateSecondary !== false;
  const boundFatigue = ctx.boundFatigue !== false;

  // Circadian scoring is disabled by default unless explicitly requested via
  // `ctx.useCircadian === true` OR caller explicitly supplied `weights.gamma > 0`
  // without setting `ctx.useCircadian = false`.
  const explicitGammaOverride =
    weights && typeof weights === 'object' && Number.isFinite(weights.gamma) && weights.gamma > 0;
  const useCircadian =
    ctx.useCircadian === true || (ctx.useCircadian !== false && explicitGammaOverride);
  const effectiveGamma = useCircadian ? (w.gamma > 0 ? w.gamma : 0.15) : 0;

  // 1. Content / cluster centroid similarity
  let content = 0;
  let gSim = 0;
  if (Number.isFinite(cand.contentScore)) {
    content = clamp01(cand.contentScore);
    gSim = content;
  } else {
    const resolved = resolveContentSimilarity(cand.vector, ctx);
    content = resolved.content;
    gSim = resolved.genreSim;
  }

  // Content alignment gate: 0 when content === 0, smoothly approaching 1 as content -> 1
  const hasAnchor = Boolean(
    Number.isFinite(cand.contentScore) ||
      (ctx.centroid && norm(ctx.centroid) > 0) ||
      (Array.isArray(ctx.centroids) && ctx.centroids.length > 0)
  );
  const contentGate = gateSecondary && hasAnchor ? clamp01(Math.pow(content, 0.75)) : 1;

  // 2. Collaborative filtering signal: s_cf
  let cf = 0;
  if (Number.isFinite(cand.cfScore)) {
    cf = clamp01(cand.cfScore);
  } else if (Number.isFinite(cand.s_cf)) {
    cf = clamp01(cand.s_cf);
  }

  // 3. Circadian time-slot affinity: s_time (0 when circadian disabled)
  let time = 0;
  if (useCircadian) {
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

  // 5. Recency fatigue penalty: p_fatigue in [0, 1] (with normalized artist::title fallback)
  let fatigue = 0;
  if (Number.isFinite(cand.fatigue)) {
    fatigue = clamp01(cand.fatigue);
  } else if (Number.isFinite(cand.p_fatigue)) {
    fatigue = clamp01(cand.p_fatigue);
  } else if (ctx.fatigueScores && typeof ctx.fatigueScores === 'object') {
    const fTracks = ctx.fatigueScores.tracks;
    const fTrackSigs = ctx.fatigueScores.trackSigs;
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
      let trkF = lookupNumber(fTracks, keys.trackKey);
      if (trkF === null && keys.trackSig) {
        trkF = lookupNumber(fTrackSigs, keys.trackSig);
        if (trkF === null) {
          trkF = lookupNumber(fTracks, keys.trackSig);
        }
      }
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

  const secondarySum =
    w.beta * cf +
    effectiveGamma * time +
    w.delta * cooccurrence +
    w.albumAffinityWeight * albumAffinity +
    w.noveltyWeight * novelty;

  const rawFatiguePenalty = w.eta * fatigue;
  // Bound fatigue relative to content so a heavily played genuine in-cluster track
  // rotates behind fresh in-cluster tracks without ever falling below fringe tracks.
  const fatiguePenalty =
    boundFatigue && hasAnchor && content > 0
      ? Math.min(rawFatiguePenalty, 0.35 * Math.max(0.15, w.alpha * content))
      : rawFatiguePenalty;

  const rawScore = w.alpha * content + contentGate * secondarySum - fatiguePenalty;
  const score = Number.isFinite(rawScore) ? rawScore : 0;

  return {
    score,
    components: {
      content,
      genreSimilarity: gSim,
      contentGate,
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
 * Score and coherence-gate track candidates for a specific taste cluster centroid.
 *
 * Hard purity gate: rejects any candidate with an empty vector or
 * `genreSimilarity(cand.vector, clusterCentroid) < minContentSimilarity` (default 0.30).
 * Circadian scoring is OFF by default (`useCircadian: false`) so genre cluster
 * mixes never pull off-genre tracks from the current time of day.
 *
 * @param {Array<Object>} candidates
 * @param {Object<string, number>} clusterCentroid
 * @param {Object} [context]
 * @param {number} [context.minContentSimilarity=0.30] - Hard genreSimilarity floor
 * @param {boolean} [context.useCircadian=false] - Enable circadian time affinity (for circadian mixes)
 * @param {Object} [weights]
 * @returns {Array<Object>} Filtered & sorted array of coherent candidates augmented with `score` and `components`
 */
function scoreCandidatesForCluster(candidates, clusterCentroid, context, weights) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return [];
  }
  const baseCtx = context && typeof context === 'object' ? context : {};
  const minContentSimilarity =
    Number.isFinite(baseCtx.minContentSimilarity) && baseCtx.minContentSimilarity >= 0
      ? baseCtx.minContentSimilarity
      : DEFAULT_MIN_CONTENT_SIMILARITY;
  const useCircadian = baseCtx.useCircadian === true;
  const centroidVec = clusterCentroid && typeof clusterCentroid === 'object' ? clusterCentroid : {};

  if (minContentSimilarity > 0 && norm(centroidVec) <= 0) {
    return [];
  }

  const ctx = Object.assign({}, baseCtx, {
    centroid: centroidVec,
    isAlbum: false,
    useCircadian,
    gateSecondary: baseCtx.gateSecondary !== false,
    boundFatigue: baseCtx.boundFatigue !== false,
  });

  // Gently modulate alpha/beta with explorationWeight while keeping alpha dominant (>= 0.48).
  const baseWeights = Object.assign({}, DEFAULT_WEIGHTS);
  if (Number.isFinite(ctx.explorationWeight)) {
    const exp = clamp01(ctx.explorationWeight);
    const shift = (exp - 0.3) * 0.08;
    baseWeights.alpha = Math.max(0.48, DEFAULT_WEIGHTS.alpha - shift);
    baseWeights.beta = Math.max(0.1, DEFAULT_WEIGHTS.beta + shift);
  }
  const effectiveWeights = mergeWeights(baseWeights, weights);
  if (!useCircadian) {
    effectiveWeights.gamma = 0;
  }

  const simFn = ctx.useGenreSimilarity === false ? cosineSimilarity : genreSimilarity;
  const entries = [];

  for (let i = 0; i < candidates.length; i += 1) {
    const cand = candidates[i];
    if (!cand || typeof cand !== 'object') {
      continue;
    }

    // Hard content-coherence gate: reject empty vectors and off-genre tracks outright
    if (minContentSimilarity > 0) {
      if (Number.isFinite(cand.contentScore)) {
        if (cand.contentScore < minContentSimilarity) {
          continue;
        }
      } else {
        if (!cand.vector || typeof cand.vector !== 'object' || norm(cand.vector) <= 0) {
          continue;
        }
        const gSim = simFn(cand.vector, centroidVec);
        if (gSim < minContentSimilarity) {
          continue;
        }
      }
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
 * @param {number} [context.minContentSimilarity=0.20]
 * @param {Object} [weights]
 * @returns {Array<Object>} New sorted array of albums augmented with `score` and `components`
 */
function scoreAlbumsForWeek(albums, context, weights) {
  if (!Array.isArray(albums) || albums.length === 0) {
    return [];
  }
  const baseCtx = context && typeof context === 'object' ? context : {};
  const ctx = Object.assign({}, baseCtx, {
    isAlbum: true,
    useCircadian: baseCtx.useCircadian === true,
    gateSecondary: baseCtx.gateSecondary !== false,
    boundFatigue: baseCtx.boundFatigue !== false,
  });
  const effectiveWeights = mergeWeights(ALBUM_WEEK_WEIGHTS, weights);
  const maxFatigue =
    Number.isFinite(ctx.maxFatigue) && ctx.maxFatigue >= 0 ? ctx.maxFatigue : null;
  const hasCentroids = Boolean(
    (ctx.centroid && norm(ctx.centroid) > 0) ||
      (Array.isArray(ctx.centroids) && ctx.centroids.length > 0)
  );
  const minContentSimilarity =
    Number.isFinite(ctx.minContentSimilarity) && ctx.minContentSimilarity >= 0
      ? ctx.minContentSimilarity
      : hasCentroids
      ? DEFAULT_ALBUM_MIN_CONTENT_SIMILARITY
      : 0;

  const entries = [];
  for (let i = 0; i < albums.length; i += 1) {
    const alb = albums[i];
    if (!alb || typeof alb !== 'object') {
      continue;
    }
    const result = scoreCandidate(alb, ctx, effectiveWeights);
    if (minContentSimilarity > 0 && result.components.genreSimilarity < minContentSimilarity) {
      continue;
    }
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
 * recently overplayed albums (and off-genre albums when centroids exist).
 *
 * @param {Array<Object>} albums
 * @param {Object} [context]
 * @param {number} [context.maxFatigue=0.35]
 * @param {number} [context.minContentSimilarity=0.20]
 * @param {number} [context.maxKnownPlays]
 * @param {Object} [weights]
 * @returns {Array<Object>} New sorted array of discovery albums with `score` and `components`
 */
function scoreAlbumsDeepDiscovery(albums, context, weights) {
  if (!Array.isArray(albums) || albums.length === 0) {
    return [];
  }
  const baseCtx = context && typeof context === 'object' ? context : {};
  const ctx = Object.assign({}, baseCtx, {
    isAlbum: true,
    useCircadian: baseCtx.useCircadian === true,
    gateSecondary: baseCtx.gateSecondary !== false,
    boundFatigue: false,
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
  const hasCentroids = Boolean(
    (ctx.centroid && norm(ctx.centroid) > 0) ||
      (Array.isArray(ctx.centroids) && ctx.centroids.length > 0)
  );
  const minContentSimilarity =
    Number.isFinite(ctx.minContentSimilarity) && ctx.minContentSimilarity >= 0
      ? ctx.minContentSimilarity
      : hasCentroids
      ? DEFAULT_ALBUM_MIN_CONTENT_SIMILARITY
      : 0;

  const entries = [];
  for (let i = 0; i < albums.length; i += 1) {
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
    if (minContentSimilarity > 0 && result.components.genreSimilarity < minContentSimilarity) {
      continue;
    }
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
  DEFAULT_MIN_CONTENT_SIMILARITY,
  DEFAULT_ALBUM_MIN_CONTENT_SIMILARITY,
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
