'use strict';

/**
 * Sparse vector algebra and TF-IDF feature representation utilities.
 *
 * All sparse vectors are represented as plain JavaScript objects mapping
 * string feature tokens to finite numeric weights (`{ [token]: number }`)
 * so they can be serialized directly with `JSON.stringify` in QuickJS.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Check if a key is safe to store on a plain object.
 * @param {string} key
 * @returns {boolean}
 */
function isSafeKey(key) {
  return typeof key === 'string' && key.length > 0 && !UNSAFE_KEYS.has(key);
}

/**
 * Normalize a text token (tag, genre, artist key) into a canonical lowercase form.
 * @param {string} raw
 * @returns {string}
 */
function normalizeToken(raw) {
  if (typeof raw !== 'string') {
    return '';
  }
  return raw.trim().toLowerCase().replace(/\s+/g, ' ');
}

/**
 * Convert a release year (number or date string like "1994-05-12") into a
 * decade bucket token such as "decade:1990s". Returns null if invalid.
 * @param {number|string|null|undefined} year
 * @returns {string|null}
 */
function yearToDecade(year) {
  if (year === null || year === undefined) {
    return null;
  }
  let y = NaN;
  if (typeof year === 'number') {
    y = Math.floor(year);
  } else if (typeof year === 'string') {
    const match = year.match(/\b(1[89]\d{2}|20\d{2})\b/);
    if (match) {
      y = parseInt(match[1], 10);
    }
  }
  if (!Number.isFinite(y) || y < 1800 || y > 2099) {
    return null;
  }
  const decade = Math.floor(y / 10) * 10;
  return 'decade:' + decade + 's';
}

/**
 * Sparse dot product between two vectors `a` and `b`.
 * Iterates over the smaller vector for speed.
 * @param {Object<string, number>|null|undefined} a
 * @param {Object<string, number>|null|undefined} b
 * @returns {number}
 */
function dot(a, b) {
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') {
    return 0;
  }
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length === 0 || keysB.length === 0) {
    return 0;
  }

  const small = keysA.length <= keysB.length ? a : b;
  const large = keysA.length <= keysB.length ? b : a;
  const smallKeys = keysA.length <= keysB.length ? keysA : keysB;

  let sum = 0;
  for (let i = 0; i < smallKeys.length; i++) {
    const k = smallKeys[i];
    if (!Object.prototype.hasOwnProperty.call(large, k)) {
      continue;
    }
    const va = small[k];
    const vb = large[k];
    if (Number.isFinite(va) && Number.isFinite(vb)) {
      sum += va * vb;
    }
  }
  return Number.isFinite(sum) ? sum : 0;
}

/**
 * Compute the L2 (Euclidean) norm of a sparse vector.
 * @param {Object<string, number>|null|undefined} v
 * @returns {number}
 */
function norm(v) {
  if (!v || typeof v !== 'object') {
    return 0;
  }
  const keys = Object.keys(v);
  let sumSq = 0;
  for (let i = 0; i < keys.length; i++) {
    const val = v[keys[i]];
    if (Number.isFinite(val)) {
      sumSq += val * val;
    }
  }
  if (!Number.isFinite(sumSq) || sumSq <= 0) {
    return 0;
  }
  return Math.sqrt(sumSq);
}

/**
 * Return a new L2-normalized copy of sparse vector `v`.
 * Returns `{}` for empty or zero-norm vectors.
 * @param {Object<string, number>|null|undefined} v
 * @returns {Object<string, number>}
 */
function l2Normalize(v) {
  const n = norm(v);
  if (n <= 0 || !Number.isFinite(n)) {
    return {};
  }
  const out = {};
  const keys = Object.keys(v);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (!isSafeKey(k)) {
      continue;
    }
    const val = v[k];
    if (Number.isFinite(val) && val !== 0) {
      out[k] = val / n;
    }
  }
  return out;
}

/**
 * Compute cosine similarity between two sparse vectors, clamped to [-1, 1].
 * Returns 0 if either vector has zero norm or is invalid.
 * @param {Object<string, number>|null|undefined} a
 * @param {Object<string, number>|null|undefined} b
 * @returns {number}
 */
function cosineSimilarity(a, b) {
  const normA = norm(a);
  if (normA <= 0) {
    return 0;
  }
  const normB = norm(b);
  if (normB <= 0) {
    return 0;
  }
  const raw = dot(a, b) / (normA * normB);
  if (!Number.isFinite(raw)) {
    return 0;
  }
  if (raw > 1) {
    return 1;
  }
  if (raw < -1) {
    return -1;
  }
  return raw;
}

/**
 * Accumulate `weight * vec` into `target` in place and return `target`.
 * Creates a new object if `target` is null/undefined.
 * @param {Object<string, number>|null|undefined} target
 * @param {Object<string, number>|null|undefined} vec
 * @param {number} [weight=1]
 * @returns {Object<string, number>}
 */
function addScaled(target, vec, weight) {
  const dest = target && typeof target === 'object' ? target : {};
  const w = weight === undefined ? 1 : weight;
  if (!vec || typeof vec !== 'object' || !Number.isFinite(w) || w === 0) {
    return dest;
  }
  const keys = Object.keys(vec);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (!isSafeKey(k)) {
      continue;
    }
    const val = vec[k];
    if (!Number.isFinite(val) || val === 0) {
      continue;
    }
    const prev = Object.prototype.hasOwnProperty.call(dest, k) ? dest[k] : 0;
    const next = prev + val * w;
    if (Number.isFinite(next) && next !== 0) {
      dest[k] = next;
    } else if (Object.prototype.hasOwnProperty.call(dest, k)) {
      delete dest[k];
    }
  }
  return dest;
}

/**
 * Compute the L2-normalized weighted centroid of an array of sparse vectors.
 * Skips invalid vectors and non-positive/non-finite weights.
 * @param {Array<Object<string, number>>} vectors
 * @param {Array<number>} [weights]
 * @returns {Object<string, number>}
 */
function centroid(vectors, weights) {
  if (!Array.isArray(vectors) || vectors.length === 0) {
    return {};
  }
  const acc = {};
  const hasWeights = Array.isArray(weights);
  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i];
    if (!v || typeof v !== 'object') {
      continue;
    }
    const w = hasWeights ? weights[i] : 1;
    if (!Number.isFinite(w) || w <= 0) {
      continue;
    }
    addScaled(acc, v, w);
  }
  return l2Normalize(acc);
}

/**
 * Convert flexible token inputs (Map, plain Object, or Array of strings/objects)
 * into a sanitized `{ [token]: weight }` map of positive finite weights.
 * @param {Map|Object|Array|null|undefined} tokens
 * @returns {Object<string, number>}
 */
function normalizeTokenInput(tokens) {
  const result = {};
  if (!tokens) {
    return result;
  }

  function addEntry(rawKey, rawWeight) {
    const key = normalizeToken(rawKey);
    if (!isSafeKey(key)) {
      return;
    }
    const w = rawWeight === undefined || rawWeight === null ? 1 : Number(rawWeight);
    if (!Number.isFinite(w) || w <= 0) {
      return;
    }
    const prev = Object.prototype.hasOwnProperty.call(result, key) ? result[key] : 0;
    result[key] = prev + w;
  }

  if (tokens instanceof Map) {
    tokens.forEach((val, key) => {
      addEntry(key, val);
    });
    return result;
  }

  if (Array.isArray(tokens)) {
    for (let i = 0; i < tokens.length; i++) {
      const entry = tokens[i];
      if (typeof entry === 'string') {
        addEntry(entry, 1);
      } else if (entry && typeof entry === 'object') {
        const key = entry.token || entry.name || entry.tag || entry.key || '';
        let w = 1;
        if (Number.isFinite(entry.weight)) {
          w = entry.weight;
        } else if (Number.isFinite(entry.score)) {
          w = entry.score;
        } else if (Number.isFinite(entry.count) && entry.count > 0) {
          w = Math.log1p(entry.count);
        }
        addEntry(key, w);
      }
    }
    return result;
  }

  if (typeof tokens === 'object') {
    const keys = Object.keys(tokens);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      addEntry(k, tokens[k]);
    }
  }
  return result;
}

/**
 * Build weighted feature tokens for an entity (track, album, or artist) from
 * its tags/genres, release year (decade bucket), and session co-occurring artists.
 *
 * @param {Object} params
 * @param {Array|Object|Map} [params.tags] - Tags with optional weights/counts
 * @param {Array|Object|Map} [params.genres] - Optional explicit genres
 * @param {Array|Object|Map} [params.subgenres] - Optional explicit subgenres
 * @param {number|string|null} [params.year] - Release year or date string
 * @param {Array|Object|Map} [params.coArtists] - Co-occurring artist keys/weights
 * @param {number} [params.tagWeight=1.0]
 * @param {number} [params.genreWeight=1.2]
 * @param {number} [params.decadeWeight=0.75]
 * @param {number} [params.coArtistWeight=0.5]
 * @returns {Object<string, number>}
 */
function buildEntityFeatures(params) {
  const input = params && typeof params === 'object' ? params : {};
  const tagWeight = Number.isFinite(input.tagWeight) ? input.tagWeight : 1.0;
  const genreWeight = Number.isFinite(input.genreWeight) ? input.genreWeight : 1.2;
  const decadeWeight = Number.isFinite(input.decadeWeight) ? input.decadeWeight : 0.75;
  const coArtistWeight = Number.isFinite(input.coArtistWeight) ? input.coArtistWeight : 0.5;

  const features = {};

  if (input.tags) {
    const normalizedTags = normalizeTokenInput(input.tags);
    addScaled(features, normalizedTags, tagWeight);
  }

  if (input.genres) {
    const normalizedGenres = normalizeTokenInput(input.genres);
    addScaled(features, normalizedGenres, genreWeight);
  }

  if (input.subgenres) {
    const normalizedSubgenres = normalizeTokenInput(input.subgenres);
    addScaled(features, normalizedSubgenres, tagWeight);
  }

  const decadeToken = yearToDecade(input.year);
  if (decadeToken && decadeWeight > 0) {
    const prev = Object.prototype.hasOwnProperty.call(features, decadeToken)
      ? features[decadeToken]
      : 0;
    features[decadeToken] = prev + decadeWeight;
  }

  if (input.coArtists && coArtistWeight > 0) {
    const rawCo = normalizeTokenInput(input.coArtists);
    const coKeys = Object.keys(rawCo);
    for (let i = 0; i < coKeys.length; i++) {
      const rawKey = coKeys[i];
      const token = rawKey.indexOf('co:') === 0 ? rawKey : 'co:' + rawKey;
      if (!isSafeKey(token)) {
        continue;
      }
      const w = rawCo[rawKey] * coArtistWeight;
      if (Number.isFinite(w) && w > 0) {
        const prev = Object.prototype.hasOwnProperty.call(features, token)
          ? features[token]
          : 0;
        features[token] = prev + w;
      }
    }
  }

  return features;
}

/**
 * Compute smoothed TF-IDF L2-normalized sparse vectors for a collection of docs.
 *
 * Smoothed IDF formula: idf(t) = ln((N + 1) / (df(t) + 1)) + 1
 *
 * @param {Array<{ id: string, tokens: Map|Object|Array }>} docs
 * @param {Object} [options]
 * @param {boolean} [options.sublinearTf=false] - Use 1 + ln(tf) when tf > 0
 * @param {number} [options.minDf=1] - Minimum document frequency to keep a term
 * @param {number} [options.maxDfRatio=1.0] - Max fraction of docs a term may appear in
 * @returns {{ vectors: Object<string, Object<string, number>>, idf: Object<string, number>, df: Object<string, number>, docCount: number }}
 */
function buildTfIdfVectors(docs, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const sublinearTf = Boolean(opts.sublinearTf);
  const minDf = Number.isFinite(opts.minDf) && opts.minDf >= 1 ? Math.floor(opts.minDf) : 1;
  const maxDfRatio =
    Number.isFinite(opts.maxDfRatio) && opts.maxDfRatio > 0 && opts.maxDfRatio <= 1
      ? opts.maxDfRatio
      : 1.0;

  if (!Array.isArray(docs) || docs.length === 0) {
    return { vectors: {}, idf: {}, df: {}, docCount: 0 };
  }

  const parsedDocs = [];
  const df = {};

  for (let i = 0; i < docs.length; i++) {
    const doc = docs[i];
    if (!doc || doc.id === undefined || doc.id === null) {
      continue;
    }
    const id = String(doc.id);
    if (!isSafeKey(id)) {
      continue;
    }
    const tfMap = normalizeTokenInput(doc.tokens);
    parsedDocs.push({ id, tfMap });

    const terms = Object.keys(tfMap);
    for (let j = 0; j < terms.length; j++) {
      const term = terms[j];
      df[term] = (Object.prototype.hasOwnProperty.call(df, term) ? df[term] : 0) + 1;
    }
  }

  const docCount = parsedDocs.length;
  if (docCount === 0) {
    return { vectors: {}, idf: {}, df: {}, docCount: 0 };
  }

  const maxDfCount = Math.max(1, Math.floor(docCount * maxDfRatio));
  const idf = {};
  const dfTerms = Object.keys(df);
  for (let i = 0; i < dfTerms.length; i++) {
    const term = dfTerms[i];
    const count = df[term];
    if (count < minDf) {
      continue;
    }
    if (maxDfRatio < 1.0 && count > maxDfCount) {
      continue;
    }
    idf[term] = Math.log((docCount + 1) / (count + 1)) + 1;
  }

  const vectors = {};
  for (let i = 0; i < parsedDocs.length; i++) {
    const { id, tfMap } = parsedDocs[i];
    const rawVec = {};
    const terms = Object.keys(tfMap);
    for (let j = 0; j < terms.length; j++) {
      const term = terms[j];
      if (!Object.prototype.hasOwnProperty.call(idf, term)) {
        continue;
      }
      const rawTf = tfMap[term];
      if (!Number.isFinite(rawTf) || rawTf <= 0) {
        continue;
      }
      const tf = sublinearTf ? 1 + Math.log(rawTf) : rawTf;
      const val = tf * idf[term];
      if (Number.isFinite(val) && val > 0) {
        rawVec[term] = val;
      }
    }
    vectors[id] = l2Normalize(rawVec);
  }

  return { vectors, idf, df, docCount };
}

module.exports = {
  dot,
  norm,
  l2Normalize,
  cosineSimilarity,
  addScaled,
  centroid,
  buildTfIdfVectors,
  buildEntityFeatures,
  normalizeToken,
  yearToDecade,
};
