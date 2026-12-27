'use strict';

/**
 * Temporal modeling, session segmentation, PPMI co-occurrence matrices,
 * circadian listening profiles, full-album affinity, and recency fatigue.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const { addScaled, l2Normalize, genreSimilarity, normalizeToken } = require('./vectors');

const DEFAULT_DECAY_LAMBDA = 0.035;
const DEFAULT_SESSION_GAP_SECONDS = 1800;
const DEFAULT_PPMI_WINDOW_SIZE = 3;
const DEFAULT_PPMI_SHIFT = 0.5;
const DEFAULT_PPMI_MIN_CONTENT_SIM = 0.15;
const SECONDS_PER_DAY = 86400;
const TIME_SLOTS = ['morning', 'afternoon', 'evening', 'late_night'];
const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Check if a string key is safe to use as an own property on a plain object.
 * @param {string} key
 * @returns {boolean}
 */
function isSafeKey(key) {
  return typeof key === 'string' && key.length > 0 && !UNSAFE_KEYS.has(key);
}

/**
 * Extract Unix timestamp in seconds from a listen object or raw number.
 * Automatically normalizes millisecond timestamps (> 1e12) to seconds.
 * Returns null if no valid finite timestamp is present.
 * @param {Object|number} listen
 * @returns {number|null}
 */
function extractTimestampSeconds(listen) {
  let raw = null;
  if (typeof listen === 'number') {
    raw = listen;
  } else if (listen && typeof listen === 'object') {
    if (listen.listened_at !== undefined && listen.listened_at !== null) {
      raw = listen.listened_at;
    } else if (listen.listenedAt !== undefined && listen.listenedAt !== null) {
      raw = listen.listenedAt;
    } else if (listen.timestamp !== undefined && listen.timestamp !== null) {
      raw = listen.timestamp;
    } else if (listen.ts !== undefined && listen.ts !== null) {
      raw = listen.ts;
    } else if (listen.played_at !== undefined && listen.played_at !== null) {
      raw = listen.played_at;
    } else if (listen.playedAt !== undefined && listen.playedAt !== null) {
      raw = listen.playedAt;
    }
  }
  if (typeof raw === 'string' && raw.trim().length > 0) {
    const parsedNum = Number(raw);
    if (Number.isFinite(parsedNum)) {
      raw = parsedNum;
    } else {
      const parsedDate = Date.parse(raw);
      if (Number.isFinite(parsedDate)) {
        raw = parsedDate / 1000;
      }
    }
  }
  if (typeof raw !== 'number' || !Number.isFinite(raw)) {
    return null;
  }
  return raw > 1e12 ? raw / 1000 : raw;
}

/**
 * Unwrap a session entry whether passed as `Listen[]` or `{ listens: Listen[] }`.
 * @param {Array|Object} session
 * @returns {Array}
 */
function unwrapSession(session) {
  if (Array.isArray(session)) {
    return session;
  }
  if (session && typeof session === 'object' && Array.isArray(session.listens)) {
    return session.listens;
  }
  return [];
}

/**
 * Default entity key extractor for artist co-occurrence.
 * @param {Object} listen
 * @returns {string|null}
 */
function defaultArtistKey(listen) {
  if (!listen || typeof listen !== 'object') {
    return null;
  }
  const raw =
    listen.artist_key ||
    listen.artistKey ||
    listen.artist_mbid ||
    listen.artistMbid ||
    (Array.isArray(listen.artistMbids) && listen.artistMbids.length > 0
      ? listen.artistMbids[0]
      : null) ||
    listen.artist_name ||
    listen.artistName ||
    listen.artist ||
    (Array.isArray(listen.artists) && listen.artists.length > 0
      ? listen.artists[0]
      : typeof listen.artists === 'string'
      ? listen.artists.split(',')[0]
      : null);
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  return isSafeKey(trimmed) ? trimmed : null;
}

/**
 * Default album key extractor for full-album runs and fatigue tracking.
 * @param {Object} listen
 * @returns {string|null}
 */
function defaultAlbumKey(listen) {
  if (!listen || typeof listen !== 'object') {
    return null;
  }
  const raw =
    listen.album_key ||
    listen.albumKey ||
    listen.release_group_mbid ||
    listen.releaseGroupMbid ||
    listen.release_mbid ||
    listen.releaseMbid ||
    listen.release_group_name ||
    listen.releaseGroupName ||
    listen.release_name ||
    listen.releaseName ||
    listen.album_name ||
    listen.albumName ||
    listen.albumTitle ||
    listen.album;
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  return isSafeKey(trimmed) ? trimmed : null;
}

/**
 * Default track key extractor for fatigue tracking and distinct-track verification.
 * @param {Object} listen
 * @returns {string|null}
 */
function defaultTrackKey(listen) {
  if (!listen || typeof listen !== 'object') {
    return null;
  }
  const raw =
    listen.track_key ||
    listen.trackKey ||
    listen.recording_mbid ||
    listen.recordingMbid ||
    listen.recording_msid ||
    listen.track_id ||
    listen.trackId ||
    listen.id ||
    listen.track_name ||
    listen.trackName ||
    listen.track ||
    listen.title ||
    listen.name;
  if (typeof raw !== 'string' && typeof raw !== 'number') {
    return null;
  }
  const trimmed = String(raw).trim();
  return isSafeKey(trimmed) ? trimmed : null;
}

/**
 * Default vector lookup key extractor for circadian profiling.
 * @param {Object} listen
 * @returns {string|null}
 */
function defaultEntityVectorKey(listen) {
  if (!listen || typeof listen !== 'object') {
    return null;
  }
  const candidates = [
    listen.entity_key,
    listen.entityKey,
    listen.track_key,
    listen.trackKey,
    listen.recording_mbid,
    listen.recordingMbid,
    listen.album_key,
    listen.albumKey,
    listen.release_group_mbid,
    listen.releaseGroupMbid,
    listen.release_mbid,
    listen.releaseMbid,
    listen.artist_key,
    listen.artistKey,
    listen.artist_mbid,
    listen.artistMbid,
    Array.isArray(listen.artistMbids) && listen.artistMbids.length > 0
      ? listen.artistMbids[0]
      : null,
    listen.artistName,
    listen.artist,
    listen.id,
  ];
  for (let i = 0; i < candidates.length; i++) {
    const val = candidates[i];
    if (typeof val === 'string' && isSafeKey(val.trim())) {
      return val.trim();
    }
  }
  return null;
}

/**
 * Exponential temporal decay weight: w(t) = exp(-lambda * ageDays).
 * Clamps negative ages to 0 (weight = 1). Returns 0 for NaN/Infinity ages.
 *
 * @param {number} ageDays - Age of the listen in days
 * @param {number} [lambda=0.035] - Decay constant (half-life ~19.8 days at 0.035)
 * @returns {number} Weight in [0, 1]
 */
function temporalDecay(ageDays, lambda) {
  if (!Number.isFinite(ageDays)) {
    return 0;
  }
  const rate =
    lambda === undefined || lambda === null
      ? DEFAULT_DECAY_LAMBDA
      : Number.isFinite(lambda) && lambda >= 0
      ? lambda
      : DEFAULT_DECAY_LAMBDA;

  if (ageDays <= 0 || rate === 0) {
    return 1;
  }
  const w = Math.exp(-rate * ageDays);
  if (!Number.isFinite(w) || w < 0) {
    return 0;
  }
  return w > 1 ? 1 : w;
}

/**
 * Sort listens chronologically (without mutating input) and split into
 * contiguous listening sessions whenever the gap between consecutive listens
 * exceeds `gapSeconds` (default 1800s = 30 minutes).
 *
 * @param {Array<Object>} listens
 * @param {number} [gapSeconds=1800]
 * @returns {Array<Array<Object>>} Array of sessions, each an array of listens
 */
function segmentSessions(listens, gapSeconds) {
  if (!Array.isArray(listens) || listens.length === 0) {
    return [];
  }
  const maxGap =
    Number.isFinite(gapSeconds) && gapSeconds >= 0
      ? gapSeconds
      : DEFAULT_SESSION_GAP_SECONDS;

  const indexed = [];
  for (let i = 0; i < listens.length; i++) {
    const item = listens[i];
    const ts = extractTimestampSeconds(item);
    if (ts !== null) {
      indexed.push({ item, ts, idx: i });
    }
  }

  if (indexed.length === 0) {
    return [];
  }

  indexed.sort((a, b) => {
    if (a.ts !== b.ts) {
      return a.ts - b.ts;
    }
    return a.idx - b.idx;
  });

  const sessions = [];
  let current = [indexed[0].item];
  let prevTs = indexed[0].ts;

  for (let i = 1; i < indexed.length; i++) {
    const entry = indexed[i];
    if (entry.ts - prevTs > maxGap) {
      sessions.push(current);
      current = [entry.item];
    } else {
      current.push(entry.item);
    }
    prevTs = entry.ts;
  }
  if (current.length > 0) {
    sessions.push(current);
  }

  return sessions;
}

/**
 * Build a sparse Positive Pointwise Mutual Information (PPMI) co-occurrence
 * matrix from listening sessions for artists, albums, or arbitrary entities.
 *
 * Uses a distance-decayed sliding window (default windowSize=3, weight 1/dist;
 * pass `windowSize: null` explicitly for whole-session co-occurrence),
 * Context Distribution Smoothing (CDS, Levy et al. 2015) with exponent
 * `contextSmoothing` (default 0.75), SPPMI shift (default 0.5), minimum pair
 * count safeguard, and optional genre-similarity content gating to prevent
 * eclectic cross-genre listening sessions from linking unrelated artists.
 *
 * @param {Array<Array<Object>>} sessions
 * @param {function(Object): (string|Array<string>|null)} [keyExtractor]
 * @param {Object} [options]
 * @param {number} [options.minCount=2] - Minimum weighted co-occurrence count for a pair
 * @param {number} [options.contextSmoothing=0.75] - CDS exponent alpha in (0, 1]
 * @param {number} [options.shift=0.5] - SPPMI shift subtracted before clamping at 0
 * @param {number|null} [options.windowSize=3] - Sliding window size; pass null for whole-session
 * @param {boolean} [options.distanceDecay=true] - Weight window pairs by 1 / stepDistance
 * @param {number} [options.maxNeighbors=30] - Max retained neighbors per entity
 * @param {Object|Map|null} [options.entityVectors] - Optional vectors for genre content gating
 * @param {number} [options.minContentSimilarity=0.15] - Minimum genreSimilarity to keep a PPMI edge
 * @returns {Object<string, Object<string, number>>} Sparse PPMI matrix
 */
function buildPpmiMatrix(sessions, keyExtractor, options) {
  if (!Array.isArray(sessions) || sessions.length === 0) {
    return {};
  }
  const extract = typeof keyExtractor === 'function' ? keyExtractor : defaultArtistKey;
  const opts = options && typeof options === 'object' ? options : {};
  const minCount =
    Number.isFinite(opts.minCount) && opts.minCount >= 1 ? opts.minCount : 2;
  const cdsAlpha =
    Number.isFinite(opts.contextSmoothing) && opts.contextSmoothing > 0 && opts.contextSmoothing <= 1
      ? opts.contextSmoothing
      : 0.75;
  const shift =
    opts.shift !== undefined && Number.isFinite(opts.shift) && opts.shift >= 0
      ? opts.shift
      : DEFAULT_PPMI_SHIFT;
  const windowSize =
    opts.windowSize === null
      ? null
      : Number.isFinite(opts.windowSize) && opts.windowSize >= 1
      ? Math.floor(opts.windowSize)
      : DEFAULT_PPMI_WINDOW_SIZE;
  const useDistanceDecay = opts.distanceDecay !== false;
  const maxNeighbors =
    Number.isFinite(opts.maxNeighbors) && opts.maxNeighbors >= 1
      ? Math.floor(opts.maxNeighbors)
      : 30;
  const entityVectors = opts.entityVectors || null;
  const minContentSimilarity =
    Number.isFinite(opts.minContentSimilarity) && opts.minContentSimilarity >= 0
      ? opts.minContentSimilarity
      : DEFAULT_PPMI_MIN_CONTENT_SIM;

  const pairCounts = {};
  const entityTotals = {};
  let totalPairs = 0;

  function incrementPair(a, b, weight) {
    const w = Number.isFinite(weight) && weight > 0 ? weight : 1;
    if (a === b || !isSafeKey(a) || !isSafeKey(b)) {
      return;
    }
    if (!Object.prototype.hasOwnProperty.call(pairCounts, a)) {
      pairCounts[a] = {};
    }
    if (!Object.prototype.hasOwnProperty.call(pairCounts, b)) {
      pairCounts[b] = {};
    }
    pairCounts[a][b] = (Object.prototype.hasOwnProperty.call(pairCounts[a], b) ? pairCounts[a][b] : 0) + w;
    pairCounts[b][a] = (Object.prototype.hasOwnProperty.call(pairCounts[b], a) ? pairCounts[b][a] : 0) + w;
    entityTotals[a] = (Object.prototype.hasOwnProperty.call(entityTotals, a) ? entityTotals[a] : 0) + w;
    entityTotals[b] = (Object.prototype.hasOwnProperty.call(entityTotals, b) ? entityTotals[b] : 0) + w;
    totalPairs += 2 * w;
  }

  function extractKeys(listen) {
    const res = extract(listen);
    if (!res) {
      return [];
    }
    if (Array.isArray(res)) {
      const out = [];
      for (let i = 0; i < res.length; i++) {
        if (typeof res[i] === 'string') {
          const k = res[i].trim();
          if (isSafeKey(k)) {
            out.push(k);
          }
        }
      }
      return out;
    }
    if (typeof res === 'string') {
      const k = res.trim();
      return isSafeKey(k) ? [k] : [];
    }
    return [];
  }

  for (let s = 0; s < sessions.length; s++) {
    const listens = unwrapSession(sessions[s]);
    if (listens.length < 2) {
      continue;
    }

    if (windowSize === null) {
      // Explicit whole-session mode: unique entities appearing in session co-occur once.
      const uniqueSet = new Set();
      for (let i = 0; i < listens.length; i++) {
        const ks = extractKeys(listens[i]);
        for (let j = 0; j < ks.length; j++) {
          uniqueSet.add(ks[j]);
        }
      }
      const uniqueKeys = Array.from(uniqueSet);
      for (let i = 0; i < uniqueKeys.length; i++) {
        for (let j = i + 1; j < uniqueKeys.length; j++) {
          incrementPair(uniqueKeys[i], uniqueKeys[j], 1);
        }
      }
    } else {
      // Distance-decayed sliding window over ordered sequence of listens in session.
      const seq = [];
      for (let i = 0; i < listens.length; i++) {
        const ks = extractKeys(listens[i]);
        if (ks.length > 0) {
          seq.push(ks);
        }
      }
      for (let i = 0; i < seq.length; i++) {
        const end = Math.min(seq.length - 1, i + windowSize);
        const bestDistForPair = Object.create(null);
        for (let j = i + 1; j <= end; j++) {
          const dist = j - i;
          for (let aIdx = 0; aIdx < seq[i].length; aIdx++) {
            for (let bIdx = 0; bIdx < seq[j].length; bIdx++) {
              const ka = seq[i][aIdx];
              const kb = seq[j][bIdx];
              if (ka === kb) {
                continue;
              }
              const pairId = ka < kb ? ka + '\0' + kb : kb + '\0' + ka;
              if (bestDistForPair[pairId] === undefined || dist < bestDistForPair[pairId]) {
                bestDistForPair[pairId] = dist;
              }
            }
          }
        }
        const pairIds = Object.keys(bestDistForPair);
        for (let p = 0; p < pairIds.length; p++) {
          const pid = pairIds[p];
          const sep = pid.indexOf('\0');
          const ka = pid.slice(0, sep);
          const kb = pid.slice(sep + 1);
          const dist = bestDistForPair[pid];
          const w = useDistanceDecay ? 1 / dist : 1;
          incrementPair(ka, kb, w);
        }
      }
    }
  }

  if (totalPairs <= 0) {
    return {};
  }

  // Precompute smoothed context marginals c(v)^alpha and Z_alpha = sum c(v)^alpha.
  const entities = Object.keys(entityTotals);
  const smoothedTotals = {};
  let zAlpha = 0;
  for (let i = 0; i < entities.length; i++) {
    const e = entities[i];
    const smoothed = Math.pow(entityTotals[e], cdsAlpha);
    smoothedTotals[e] = smoothed;
    zAlpha += smoothed;
  }

  if (!Number.isFinite(zAlpha) || zAlpha <= 0) {
    return {};
  }

  const ppmi = {};
  for (let i = 0; i < entities.length; i++) {
    const u = entities[i];
    const neighbors = pairCounts[u];
    const cu = entityTotals[u];
    if (!neighbors || cu <= 0) {
      continue;
    }

    const vecU = entityVectors ? lookupVector(entityVectors, u) : null;
    if (entityVectors && (!vecU || Object.keys(vecU).length === 0)) {
      continue;
    }

    const scored = [];
    const neighborKeys = Object.keys(neighbors);
    for (let j = 0; j < neighborKeys.length; j++) {
      const v = neighborKeys[j];
      const cuv = neighbors[v];
      if (cuv < minCount) {
        continue;
      }
      if (entityVectors) {
        const vecV = lookupVector(entityVectors, v);
        if (!vecV || Object.keys(vecV).length === 0) {
          continue;
        }
        if (genreSimilarity(vecU, vecV) < minContentSimilarity) {
          continue;
        }
      }
      const denom = cu * smoothedTotals[v];
      if (denom <= 0) {
        continue;
      }
      const ratio = (cuv * zAlpha) / denom;
      if (!Number.isFinite(ratio) || ratio <= 0) {
        continue;
      }
      const score = Math.log(ratio) - shift;
      if (Number.isFinite(score) && score > 0) {
        scored.push({ key: v, score });
      }
    }

    if (scored.length === 0) {
      continue;
    }

    scored.sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
    });

    const row = {};
    const limit = Math.min(scored.length, maxNeighbors);
    for (let j = 0; j < limit; j++) {
      row[scored[j].key] = scored[j].score;
    }
    ppmi[u] = row;
  }

  return ppmi;
}

/**
 * Filter an existing sparse PPMI matrix by musical content similarity,
 * removing edges between entities whose `genreSimilarity` is below
 * `minContentSimilarity` (or lacking feature vectors).
 *
 * @param {Object<string, Object<string, number>>} ppmiMatrix
 * @param {Object|Map} entityVectors
 * @param {number} [minContentSimilarity=0.15]
 * @returns {Object<string, Object<string, number>>}
 */
function filterPpmiByContent(ppmiMatrix, entityVectors, minContentSimilarity) {
  if (!ppmiMatrix || typeof ppmiMatrix !== 'object' || !entityVectors) {
    return {};
  }
  const threshold =
    Number.isFinite(minContentSimilarity) && minContentSimilarity >= 0
      ? minContentSimilarity
      : DEFAULT_PPMI_MIN_CONTENT_SIM;

  const filtered = {};
  const keys = Object.keys(ppmiMatrix);
  for (let i = 0; i < keys.length; i++) {
    const u = keys[i];
    const row = ppmiMatrix[u];
    if (!row || typeof row !== 'object') {
      continue;
    }
    const vecU = lookupVector(entityVectors, u);
    if (!vecU || Object.keys(vecU).length === 0) {
      continue;
    }
    const outRow = {};
    let kept = 0;
    const nKeys = Object.keys(row);
    for (let j = 0; j < nKeys.length; j++) {
      const v = nKeys[j];
      const val = row[v];
      if (!Number.isFinite(val) || val <= 0) {
        continue;
      }
      const vecV = lookupVector(entityVectors, v);
      if (!vecV || Object.keys(vecV).length === 0) {
        continue;
      }
      if (genreSimilarity(vecU, vecV) >= threshold) {
        outRow[v] = val;
        kept += 1;
      }
    }
    if (kept > 0) {
      filtered[u] = outRow;
    }
  }
  return filtered;
}

/**
 * Map a local hour (0-23, wraps cleanly for any integer) to one of 4 circadian slots:
 *   - morning:    5..11
 *   - afternoon: 12..17
 *   - evening:   18..22
 *   - late_night: 23, 0..4
 *
 * @param {number} hour
 * @returns {'morning'|'afternoon'|'evening'|'late_night'}
 */
function getTimeSlot(hour) {
  if (!Number.isFinite(hour)) {
    return 'afternoon';
  }
  const h = ((Math.floor(hour) % 24) + 24) % 24;
  if (h >= 5 && h <= 11) {
    return 'morning';
  }
  if (h >= 12 && h <= 17) {
    return 'afternoon';
  }
  if (h >= 18 && h <= 22) {
    return 'evening';
  }
  return 'late_night';
}

/**
 * Lookup a vector by key from either a Map or a plain Object.
 * @param {Map|Object} entityVectors
 * @param {string} key
 * @returns {Object<string, number>|null}
 */
function lookupVector(entityVectors, key) {
  if (!entityVectors || !key) {
    return null;
  }
  if (entityVectors instanceof Map) {
    return entityVectors.get(key) || null;
  }
  if (typeof entityVectors === 'object' && Object.prototype.hasOwnProperty.call(entityVectors, key)) {
    return entityVectors[key] || null;
  }
  return null;
}

/**
 * Build 4 L2-normalized circadian taste profiles (`morning`, `afternoon`,
 * `evening`, `late_night`) from user listens and their corresponding feature vectors.
 *
 * Uses UTC hour arithmetic with `tzOffsetMinutes` (e.g. -300 for UTC-5, +60 for UTC+1)
 * so results are 100% deterministic regardless of host timezone.
 *
 * @param {Array<Object>} listens
 * @param {Object<string, Object<string, number>>|Map} entityVectors
 * @param {number} [tzOffsetMinutes=0] - Offset from UTC in minutes
 * @param {Object} [options]
 * @param {function(Object): (string|null)} [options.keyExtractor] - Maps listen -> vector key
 * @param {number} [options.nowTs] - Reference Unix timestamp for temporal decay (seconds)
 * @param {number} [options.decayLambda=0.035] - Exponential decay lambda when nowTs is set
 * @returns {{ morning: Object<string, number>, afternoon: Object<string, number>, evening: Object<string, number>, late_night: Object<string, number> }}
 */
function buildCircadianProfile(listens, entityVectors, tzOffsetMinutes, options) {
  const accumulators = {
    morning: {},
    afternoon: {},
    evening: {},
    late_night: {},
  };

  if (!Array.isArray(listens) || listens.length === 0 || !entityVectors) {
    return accumulators;
  }

  const offsetMin = Number.isFinite(tzOffsetMinutes) ? tzOffsetMinutes : 0;
  const offsetSec = offsetMin * 60;
  const opts = options && typeof options === 'object' ? options : {};
  const extractKey =
    typeof opts.keyExtractor === 'function' ? opts.keyExtractor : null;
  const nowSec =
    opts.nowTs !== undefined && opts.nowTs !== null
      ? extractTimestampSeconds(opts.nowTs)
      : null;
  const decayLambda =
    Number.isFinite(opts.decayLambda) && opts.decayLambda >= 0
      ? opts.decayLambda
      : DEFAULT_DECAY_LAMBDA;

  for (let i = 0; i < listens.length; i++) {
    const listen = listens[i];
    if (!listen || typeof listen !== 'object') {
      continue;
    }
    const ts = extractTimestampSeconds(listen);
    if (ts === null) {
      continue;
    }

    let vec = null;
    if (extractKey) {
      const k = extractKey(listen);
      if (k) {
        vec = lookupVector(entityVectors, k);
      }
    } else {
      // Try likely keys in priority order (track -> album -> artist -> custom entity_key).
      const candidateKeys = [
        listen.entity_key,
        listen.entityKey,
        listen.track_key,
        listen.trackKey,
        listen.recording_mbid,
        listen.recordingMbid,
        listen.album_key,
        listen.albumKey,
        listen.release_group_mbid,
        listen.releaseGroupMbid,
        listen.release_mbid,
        listen.releaseMbid,
        listen.artist_key,
        listen.artistKey,
        listen.artist_mbid,
        listen.artistMbid,
        Array.isArray(listen.artistMbids) && listen.artistMbids.length > 0
          ? listen.artistMbids[0]
          : null,
        listen.artistName,
        listen.artist,
        listen.id,
      ];
      for (let j = 0; j < candidateKeys.length; j++) {
        const ck = candidateKeys[j];
        if (typeof ck === 'string' && ck.length > 0) {
          const found = lookupVector(entityVectors, ck);
          if (found) {
            vec = found;
            break;
          }
        }
      }
      if (!vec) {
        const fallbackKey = defaultEntityVectorKey(listen);
        if (fallbackKey) {
          vec = lookupVector(entityVectors, fallbackKey);
        }
      }
    }

    if (!vec || typeof vec !== 'object') {
      continue;
    }

    const localDate = new Date((ts + offsetSec) * 1000);
    const localHour = localDate.getUTCHours();
    const slot = getTimeSlot(localHour);

    let weight = 1;
    if (Number.isFinite(listen.weight) && listen.weight > 0) {
      weight = listen.weight;
    } else if (nowSec !== null) {
      const ageDays = Math.max(0, (nowSec - ts) / SECONDS_PER_DAY);
      weight = temporalDecay(ageDays, decayLambda);
    }

    if (weight > 0) {
      addScaled(accumulators[slot], vec, weight);
    }
  }

  return {
    morning: l2Normalize(accumulators.morning),
    afternoon: l2Normalize(accumulators.afternoon),
    evening: l2Normalize(accumulators.evening),
    late_night: l2Normalize(accumulators.late_night),
  };
}

/**
 * Detect full-album listening runs (>= minRunLength consecutive listens from the
 * same album within a session).
 *
 * @param {Array<Array<Object>>} sessions
 * @param {Object} [options]
 * @param {number} [options.minRunLength=4]
 * @param {function(Object): (string|null)} [options.albumKeyExtractor]
 * @param {function(Object): (string|null)} [options.trackKeyExtractor]
 * @param {boolean} [options.requireDistinctTracks=true]
 * @returns {Array<{ albumKey: string, length: number, distinctTracks: number, startTs: number|null, endTs: number|null }>}
 */
function detectAlbumRuns(sessions, options) {
  if (!Array.isArray(sessions) || sessions.length === 0) {
    return [];
  }
  const opts = options && typeof options === 'object' ? options : {};
  const minRunLength =
    Number.isFinite(opts.minRunLength) && opts.minRunLength >= 2
      ? Math.floor(opts.minRunLength)
      : 4;
  const extractAlbum =
    typeof opts.albumKeyExtractor === 'function' ? opts.albumKeyExtractor : defaultAlbumKey;
  const extractTrack =
    typeof opts.trackKeyExtractor === 'function' ? opts.trackKeyExtractor : defaultTrackKey;
  const requireDistinct = opts.requireDistinctTracks !== false;
  const minDistinct = Math.min(minRunLength, 3);

  const runs = [];

  function flushRun(albumKey, runListens) {
    if (!albumKey || runListens.length < minRunLength) {
      return;
    }
    const trackSet = new Set();
    let hasAnyTrackId = false;
    for (let i = 0; i < runListens.length; i++) {
      const tk = extractTrack(runListens[i]);
      if (tk !== null) {
        hasAnyTrackId = true;
        trackSet.add(tk);
      }
    }
    if (requireDistinct && hasAnyTrackId && trackSet.size < minDistinct) {
      return;
    }
    runs.push({
      albumKey,
      length: runListens.length,
      distinctTracks: hasAnyTrackId ? trackSet.size : runListens.length,
      startTs: extractTimestampSeconds(runListens[0]),
      endTs: extractTimestampSeconds(runListens[runListens.length - 1]),
    });
  }

  for (let s = 0; s < sessions.length; s++) {
    const listens = unwrapSession(sessions[s]);
    if (listens.length < minRunLength) {
      continue;
    }
    let currentAlbum = null;
    let currentRun = [];

    for (let i = 0; i < listens.length; i++) {
      const listen = listens[i];
      const albumKey = extractAlbum(listen);
      if (albumKey && albumKey === currentAlbum) {
        currentRun.push(listen);
      } else {
        flushRun(currentAlbum, currentRun);
        if (albumKey) {
          currentAlbum = albumKey;
          currentRun = [listen];
        } else {
          currentAlbum = null;
          currentRun = [];
        }
      }
    }
    flushRun(currentAlbum, currentRun);
  }

  return runs;
}

/**
 * Compute full-album listening affinity boost scores in (0, 1] per album key,
 * based on detected consecutive full-album listening runs (>= 4 tracks).
 *
 * @param {Array<Array<Object>>} sessions
 * @param {Object} [options]
 * @param {number} [options.minRunLength=4]
 * @param {number} [options.nowTs] - Optional reference Unix timestamp for temporal decay
 * @param {number} [options.decayLambda=0.035]
 * @param {function(Object): (string|null)} [options.albumKeyExtractor]
 * @param {function(Object): (string|null)} [options.trackKeyExtractor]
 * @returns {Object<string, number>} Map of albumKey -> affinity boost in (0, 1]
 */
function computeAlbumAffinity(sessions, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const minRunLength =
    Number.isFinite(opts.minRunLength) && opts.minRunLength >= 2
      ? Math.floor(opts.minRunLength)
      : 4;
  const nowSec =
    opts.nowTs !== undefined && opts.nowTs !== null
      ? extractTimestampSeconds(opts.nowTs)
      : null;
  const decayLambda =
    Number.isFinite(opts.decayLambda) && opts.decayLambda >= 0
      ? opts.decayLambda
      : DEFAULT_DECAY_LAMBDA;

  const runs = detectAlbumRuns(sessions, opts);
  if (runs.length === 0) {
    return {};
  }

  const rawTotals = {};
  for (let i = 0; i < runs.length; i++) {
    const run = runs[i];
    if (!isSafeKey(run.albumKey)) {
      continue;
    }
    let contribution = 1 + 0.15 * Math.max(0, run.length - minRunLength);
    if (nowSec !== null && run.endTs !== null) {
      const ageDays = Math.max(0, (nowSec - run.endTs) / SECONDS_PER_DAY);
      contribution *= temporalDecay(ageDays, decayLambda);
    }
    if (Number.isFinite(contribution) && contribution > 0) {
      rawTotals[run.albumKey] =
        (Object.prototype.hasOwnProperty.call(rawTotals, run.albumKey)
          ? rawTotals[run.albumKey]
          : 0) + contribution;
    }
  }

  const affinity = {};
  const albumKeys = Object.keys(rawTotals);
  for (let i = 0; i < albumKeys.length; i++) {
    const key = albumKeys[i];
    const score = 1 - Math.exp(-0.7 * rawTotals[key]);
    affinity[key] = Math.max(0, Math.min(1, Number.isFinite(score) ? score : 0));
  }

  return affinity;
}

/**
 * Build a canonical normalized `artist::title` signature key for cross-provider
 * track fatigue alignment (e.g. aligning ListenBrainz plays with Deezer tracks).
 * @param {Object} item
 * @returns {string|null}
 */
function buildTrackSignatureKey(item) {
  if (!item || typeof item !== 'object') {
    return null;
  }
  const rawArtist =
    item.artistName ||
    item.artist_name ||
    item.artist ||
    (Array.isArray(item.artists) && item.artists.length > 0
      ? item.artists[0]
      : typeof item.artists === 'string'
      ? item.artists.split(',')[0]
      : '');
  const rawTitle =
    item.trackName || item.track_name || item.track || item.title || item.name || '';
  if (typeof rawArtist !== 'string' || typeof rawTitle !== 'string') {
    return null;
  }
  const cleanArtist = normalizeToken(
    rawArtist.replace(/\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring)\s+[^\)\]]+[\)\]]/gi, ' ')
  );
  const cleanTitle = normalizeToken(
    rawTitle
      .replace(/\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring)\s+[^\)\]]+[\)\]]/gi, ' ')
      .replace(/\s*[\(\[]\s*(?:\d{4}\s+)?remaster(?:ed)?[^\)\]]*[\)\]]/gi, ' ')
  );
  if (!cleanArtist || !cleanTitle) {
    return null;
  }
  const sig = cleanArtist + '::' + cleanTitle;
  return isSafeKey(sig) ? sig : null;
}

/**
 * Compute recency saturation / fatigue penalties p_fatigue in [0, 1] for tracks,
 * track signatures (`artist::title`), albums, and artists played heavily within
 * the recent `windowDays` window.
 *
 * Recent plays decay exponentially across the window (half-life = windowDays / 2)
 * and saturate smoothly via `1 - exp(-weightedCount / scale)`.
 *
 * @param {Array<Object>} listens
 * @param {number} [nowTs] - Reference current Unix timestamp (seconds or ms)
 * @param {number} [windowDays=7] - Recency lookback window in days
 * @param {Object} [options]
 * @param {number} [options.trackScale=2.0] - Saturation scale for tracks
 * @param {number} [options.albumScale=8.0] - Saturation scale for albums
 * @param {number} [options.artistScale=12.0] - Saturation scale for artists
 * @param {function(Object): (string|null)} [options.trackKeyExtractor]
 * @param {function(Object): (string|null)} [options.albumKeyExtractor]
 * @param {function(Object): (string|null)} [options.artistKeyExtractor]
 * @returns {{ tracks: Object<string, number>, trackSigs: Object<string, number>, albums: Object<string, number>, artists: Object<string, number> }}
 */
function computeFatigueScores(listens, nowTs, windowDays, options) {
  const empty = { tracks: {}, trackSigs: {}, albums: {}, artists: {} };
  if (!Array.isArray(listens) || listens.length === 0) {
    return empty;
  }

  const windowD = Number.isFinite(windowDays) && windowDays > 0 ? windowDays : 7;
  const opts = options && typeof options === 'object' ? options : {};
  const trackScale =
    Number.isFinite(opts.trackScale) && opts.trackScale > 0 ? opts.trackScale : 2.0;
  const albumScale =
    Number.isFinite(opts.albumScale) && opts.albumScale > 0 ? opts.albumScale : 8.0;
  const artistScale =
    Number.isFinite(opts.artistScale) && opts.artistScale > 0 ? opts.artistScale : 12.0;

  const extractTrack =
    typeof opts.trackKeyExtractor === 'function' ? opts.trackKeyExtractor : defaultTrackKey;
  const extractAlbum =
    typeof opts.albumKeyExtractor === 'function' ? opts.albumKeyExtractor : defaultAlbumKey;
  const extractArtist =
    typeof opts.artistKeyExtractor === 'function' ? opts.artistKeyExtractor : defaultArtistKey;

  let refNow =
    nowTs !== undefined && nowTs !== null ? extractTimestampSeconds(nowTs) : null;

  if (refNow === null) {
    let maxTs = -Infinity;
    for (let i = 0; i < listens.length; i++) {
      const ts = extractTimestampSeconds(listens[i]);
      if (ts !== null && ts > maxTs) {
        maxTs = ts;
      }
    }
    if (!Number.isFinite(maxTs)) {
      return empty;
    }
    refNow = maxTs;
  }

  const halfLifeDays = windowD / 2;
  const decayRate = Math.LN2 / halfLifeDays;

  const trackWeight = {};
  const trackSigWeight = {};
  const albumWeight = {};
  const artistWeight = {};

  for (let i = 0; i < listens.length; i++) {
    const listen = listens[i];
    if (!listen || typeof listen !== 'object') {
      continue;
    }
    const ts = extractTimestampSeconds(listen);
    if (ts === null) {
      continue;
    }
    const ageDays = (refNow - ts) / SECONDS_PER_DAY;
    if (ageDays > windowD) {
      continue;
    }
    const clampedAge = ageDays < 0 ? 0 : ageDays;
    const recencyWeight = Math.exp(-decayRate * clampedAge);
    if (!Number.isFinite(recencyWeight) || recencyWeight <= 0) {
      continue;
    }

    const tk = extractTrack(listen);
    if (tk && isSafeKey(tk)) {
      trackWeight[tk] =
        (Object.prototype.hasOwnProperty.call(trackWeight, tk) ? trackWeight[tk] : 0) +
        recencyWeight;
    }

    const tsig = buildTrackSignatureKey(listen);
    if (tsig) {
      trackSigWeight[tsig] =
        (Object.prototype.hasOwnProperty.call(trackSigWeight, tsig) ? trackSigWeight[tsig] : 0) +
        recencyWeight;
    }

    const ak = extractAlbum(listen);
    if (ak && isSafeKey(ak)) {
      albumWeight[ak] =
        (Object.prototype.hasOwnProperty.call(albumWeight, ak) ? albumWeight[ak] : 0) +
        recencyWeight;
    }

    const ark = extractArtist(listen);
    if (ark && isSafeKey(ark)) {
      artistWeight[ark] =
        (Object.prototype.hasOwnProperty.call(artistWeight, ark) ? artistWeight[ark] : 0) +
        recencyWeight;
    }
  }

  function saturateMap(weightMap, scale) {
    const out = {};
    const keys = Object.keys(weightMap);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const penalty = 1 - Math.exp(-weightMap[k] / scale);
      out[k] = Math.max(0, Math.min(1, Number.isFinite(penalty) ? penalty : 0));
    }
    return out;
  }

  return {
    tracks: saturateMap(trackWeight, trackScale),
    trackSigs: saturateMap(trackSigWeight, trackScale),
    albums: saturateMap(albumWeight, albumScale),
    artists: saturateMap(artistWeight, artistScale),
  };
}

module.exports = {
  DEFAULT_DECAY_LAMBDA,
  DEFAULT_SESSION_GAP_SECONDS,
  DEFAULT_PPMI_WINDOW_SIZE,
  DEFAULT_PPMI_SHIFT,
  DEFAULT_PPMI_MIN_CONTENT_SIM,
  TIME_SLOTS,
  temporalDecay,
  segmentSessions,
  buildPpmiMatrix,
  filterPpmiByContent,
  getTimeSlot,
  buildCircadianProfile,
  detectAlbumRuns,
  computeAlbumAffinity,
  computeFatigueScores,
  buildTrackSignatureKey,
  extractTimestampSeconds,
};
