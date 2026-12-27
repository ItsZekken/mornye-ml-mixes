'use strict';

/**
 * Sparse vector algebra, block-normalized TF-IDF feature representations,
 * genre-pure similarity, and weighted vector blending utilities.
 *
 * All sparse vectors are represented as plain JavaScript objects mapping
 * string feature tokens to finite numeric weights (`{ [token]: number }`)
 * so they can be serialized directly with `JSON.stringify` in QuickJS.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const taxonomy = require('./taxonomy');

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

const DEFAULT_BLOCK_WEIGHTS = Object.freeze({
  genre: 0.65,
  macro: 0.29,
  era: 0.04,
  secondary: 0.02,
  other: 0.5,
});

const NON_GENRE_PREFIXES = ['co:', 'era:', 'decade:', 'area:', 'script:', 'audio:'];

/**
 * Check if a key is safe to store on a plain object.
 * @param {string} key
 * @returns {boolean}
 */
function isSafeKey(key) {
  return typeof key === 'string' && key.length > 0 && !UNSAFE_KEYS.has(key);
}

/**
 * Normalize a text token (tag, genre, artist key) into a Unicode-safe
 * canonical lowercase form, stripping Latin diacritics while preserving
 * Unicode letters/numbers (Japanese, Korean, Cyrillic, etc.) and namespaces.
 * @param {string} raw
 * @returns {string}
 */
function normalizeToken(raw) {
  if (typeof raw !== 'string') {
    return '';
  }
  return taxonomy
    .stripLatinDiacritics(raw)
    .trim()
    .toLowerCase()
    .replace(/\s+/g, ' ');
}

/**
 * Extract a valid integer year from a number or date string (e.g. "1994-05-12").
 * @param {number|string|null|undefined} year
 * @param {number} [minYear=1800]
 * @param {number} [maxYear=2099]
 * @returns {number|null}
 */
function parseYear(year, minYear, maxYear) {
  if (year === null || year === undefined) {
    return null;
  }
  const lo = Number.isFinite(minYear) ? minYear : 1800;
  const hi = Number.isFinite(maxYear) ? maxYear : 2099;
  let y = NaN;
  if (typeof year === 'number') {
    y = Math.floor(year);
  } else if (typeof year === 'string') {
    const match = year.match(/\b(1[89]\d{2}|20\d{2})\b/);
    if (match) {
      y = parseInt(match[1], 10);
    }
  }
  if (!Number.isFinite(y) || y < lo || y > hi) {
    return null;
  }
  return y;
}

/**
 * Convert a release year (number or date string like "1994-05-12") into a
 * decade bucket token such as "decade:1990s". Returns null if invalid.
 * @param {number|string|null|undefined} year
 * @returns {string|null}
 */
function yearToDecade(year) {
  const y = parseYear(year, 1800, 2099);
  if (y === null) {
    return null;
  }
  const decade = Math.floor(y / 10) * 10;
  return 'decade:' + decade + 's';
}

/**
 * Convert a valid musical release year (1920..2030) into an era token
 * such as "era:1990s". Returns null if invalid or out of range.
 * @param {number|string|null|undefined} year
 * @returns {string|null}
 */
function yearToEra(year) {
  const y = parseYear(year, 1920, 2030);
  if (y === null) {
    return null;
  }
  const decade = Math.floor(y / 10) * 10;
  return 'era:' + decade + 's';
}

/**
 * Build soft era kernel tokens from a valid release year (1920..2030) so
 * boundary years (e.g. 2019 / 2020) share mild adjacent-decade continuity.
 * @param {number|string|null|undefined} year
 * @returns {Object<string, number>}
 */
function buildEraTokens(year) {
  const y = parseYear(year, 1920, 2030);
  if (y === null) {
    return {};
  }
  const decade = Math.floor(y / 10) * 10;
  const rem = y - decade;
  const out = {};
  if (rem === 9 && decade + 10 <= 2030) {
    out['era:' + decade + 's'] = 0.85;
    out['era:' + (decade + 10) + 's'] = 0.15;
  } else if (rem === 0 && decade - 10 >= 1920) {
    out['era:' + decade + 's'] = 0.85;
    out['era:' + (decade - 10) + 's'] = 0.15;
  } else {
    out['era:' + decade + 's'] = 1.0;
  }
  return out;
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
  for (let i = 0; i < smallKeys.length; i += 1) {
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
  for (let i = 0; i < keys.length; i += 1) {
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
  for (let i = 0; i < keys.length; i += 1) {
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
 * Classify a feature key into a block namespace:
 *   'genre' | 'macro' | 'era' | 'secondary' | 'other'
 * @param {string} key
 * @returns {'genre'|'macro'|'era'|'secondary'|'other'}
 */
function classifyFeatureBlock(key) {
  if (key.indexOf('genre:') === 0) {
    return 'genre';
  }
  if (key.indexOf('macro:') === 0) {
    return 'macro';
  }
  if (key.indexOf('era:') === 0 || key.indexOf('decade:') === 0) {
    return 'era';
  }
  if (
    key.indexOf('area:') === 0 ||
    key.indexOf('script:') === 0 ||
    key.indexOf('audio:') === 0 ||
    key.indexOf('co:') === 0
  ) {
    return 'secondary';
  }
  return 'other';
}

/**
 * Return true if `vec` contains at least one finite non-zero musical genre,
 * macro-genre, or unprefixed content feature (ignoring `co:`, `era:`,
 * `decade:`, `area:`, `script:`, `audio:`).
 * @param {Object<string, number>|null|undefined} vec
 * @returns {boolean}
 */
function hasGenreFeatures(vec) {
  if (!vec || typeof vec !== 'object') {
    return false;
  }
  const keys = Object.keys(vec);
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    const v = vec[k];
    if (!Number.isFinite(v) || v === 0) {
      continue;
    }
    if (k.indexOf('genre:') === 0 || k.indexOf('macro:') === 0) {
      return true;
    }
    let isNonGenre = false;
    for (let p = 0; p < NON_GENRE_PREFIXES.length; p += 1) {
      if (k.indexOf(NON_GENRE_PREFIXES[p]) === 0) {
        isNonGenre = true;
        break;
      }
    }
    if (!isNonGenre) {
      return true;
    }
  }
  return false;
}

/**
 * Compute cosine similarity strictly over musical `genre:` + `macro:` dimensions.
 *
 * If EITHER vector contains `genre:` or `macro:` keys, compares strictly over
 * those dimensions (so a vector with only `era:` or `co:` tokens gets 0).
 * If NEITHER vector uses `genre:`/`macro:` prefixes (legacy unprefixed vectors),
 * compares over non-prefix content keys, falling back to plain cosineSimilarity
 * when neither has non-prefix keys.
 *
 * @param {Object<string, number>|null|undefined} vecA
 * @param {Object<string, number>|null|undefined} vecB
 * @returns {number}
 */
function genreSimilarity(vecA, vecB) {
  if (!vecA || !vecB || typeof vecA !== 'object' || typeof vecB !== 'object') {
    return 0;
  }
  const keysA = Object.keys(vecA);
  const keysB = Object.keys(vecB);
  if (keysA.length === 0 || keysB.length === 0) {
    return 0;
  }

  let hasPrefixedGenre = false;
  for (let i = 0; i < keysA.length; i += 1) {
    if (keysA[i].indexOf('genre:') === 0 || keysA[i].indexOf('macro:') === 0) {
      hasPrefixedGenre = true;
      break;
    }
  }
  if (!hasPrefixedGenre) {
    for (let i = 0; i < keysB.length; i += 1) {
      if (keysB[i].indexOf('genre:') === 0 || keysB[i].indexOf('macro:') === 0) {
        hasPrefixedGenre = true;
        break;
      }
    }
  }

  if (hasPrefixedGenre) {
    const subA = {};
    const subB = {};
    for (let i = 0; i < keysA.length; i += 1) {
      const k = keysA[i];
      if (k.indexOf('genre:') === 0 || k.indexOf('macro:') === 0) {
        subA[k] = vecA[k];
      }
    }
    for (let i = 0; i < keysB.length; i += 1) {
      const k = keysB[i];
      if (k.indexOf('genre:') === 0 || k.indexOf('macro:') === 0) {
        subB[k] = vecB[k];
      }
    }
    return cosineSimilarity(subA, subB);
  }

  // Legacy unprefixed vectors: exclude non-genre prefixes if any content keys exist
  const contentA = {};
  const contentB = {};
  let hasContentA = false;
  let hasContentB = false;

  for (let i = 0; i < keysA.length; i += 1) {
    const k = keysA[i];
    let excluded = false;
    for (let p = 0; p < NON_GENRE_PREFIXES.length; p += 1) {
      if (k.indexOf(NON_GENRE_PREFIXES[p]) === 0) {
        excluded = true;
        break;
      }
    }
    if (!excluded) {
      contentA[k] = vecA[k];
      hasContentA = true;
    }
  }

  for (let i = 0; i < keysB.length; i += 1) {
    const k = keysB[i];
    let excluded = false;
    for (let p = 0; p < NON_GENRE_PREFIXES.length; p += 1) {
      if (k.indexOf(NON_GENRE_PREFIXES[p]) === 0) {
        excluded = true;
        break;
      }
    }
    if (!excluded) {
      contentB[k] = vecB[k];
      hasContentB = true;
    }
  }

  if (hasContentA || hasContentB) {
    return cosineSimilarity(contentA, contentB);
  }
  return cosineSimilarity(vecA, vecB);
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
  for (let i = 0; i < keys.length; i += 1) {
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
  for (let i = 0; i < vectors.length; i += 1) {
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
 * Compute an L2-normalized weighted blend of `[{ vec, weight }]` parts,
 * skipping empty/invalid vectors and non-positive weights.
 * Useful for track/album/artist blending and collaborator credit blending.
 *
 * @param {Array<{ vec: Object<string, number>, weight?: number }>} parts
 * @returns {Object<string, number>}
 */
function blendVectors(parts) {
  if (!Array.isArray(parts) || parts.length === 0) {
    return {};
  }
  const acc = {};
  for (let i = 0; i < parts.length; i += 1) {
    const part = parts[i];
    if (!part || typeof part !== 'object') {
      continue;
    }
    const vec = part.vec || part.vector;
    if (!vec || typeof vec !== 'object') {
      continue;
    }
    const unit = l2Normalize(vec);
    if (norm(unit) <= 0) {
      continue;
    }
    const w = Number.isFinite(part.weight) ? part.weight : 1;
    if (w <= 0) {
      continue;
    }
    addScaled(acc, unit, w);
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
    for (let i = 0; i < tokens.length; i += 1) {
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
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i];
      addEntry(k, tokens[k]);
    }
  }
  return result;
}

/**
 * Build a clean, taxonomy-sanitized feature document for an entity (track,
 * album, or artist) with separated `genre:`, `macro:`, `era:`, and optional
 * low-weight secondary (`area:`, `script:`, `audio:`) namespaces.
 *
 * Never emits `co:*` unless `options.includeCoArtists === true`.
 * Returns `{}` if the entity has zero valid genre/macro tags (never creates
 * decade-only, area-only, or `co:self` vectors).
 *
 * @param {Object} meta
 * @param {Array|Object|Map} [meta.genres] - Official genres (`isGenre: true`)
 * @param {Array|Object|Map} [meta.tags] - Tags (strings or `{ name, count, weight, isGenre, source }`)
 * @param {Array|Object|Map} [meta.userTags] - Folksonomy tags (`isGenre: false`)
 * @param {Array|Object|Map} [meta.subgenres] - Optional subgenre tags
 * @param {Array|Object|Map} [meta.deezerGenres] - Optional Deezer genre labels
 * @param {number|string|null} [meta.releaseYear] - Actual release year (preferred)
 * @param {number|string|null} [meta.year] - Fallback release year (never artist birth year!)
 * @param {string|null} [meta.area] - Artist/release area or country
 * @param {string|null} [meta.country] - Fallback country
 * @param {string|null} [meta.script] - Explicit writing script ('ja'|'ko'|'cyrillic'|'latin')
 * @param {string|null} [meta.textForScript] - Optional title/artist text for script detection
 * @param {number|null} [meta.bpm] - Optional track BPM
 * @param {number|null} [meta.gain] - Optional track ReplayGain (dB)
 * @param {Array|Object|Map} [meta.coArtists] - Co-occurring artist weights (ignored unless includeCoArtists=true)
 * @param {Object} [options]
 * @param {boolean} [options.includeCoArtists=false]
 * @param {number} [options.tagWeight=1.0]
 * @param {number} [options.macroWeight=1.0]
 * @param {number} [options.eraWeight=1.0]
 * @param {number} [options.secondaryWeight=1.0]
 * @param {number} [options.coArtistWeight=0.5]
 * @returns {Object<string, number>}
 */
function buildEntityFeatureDoc(meta, options) {
  const input = meta && typeof meta === 'object' ? meta : {};
  const opts = options && typeof options === 'object' ? options : {};
  const includeCoArtists = opts.includeCoArtists === true;
  const tagWeight = Number.isFinite(opts.tagWeight) ? opts.tagWeight : 1.0;
  const macroWeight = Number.isFinite(opts.macroWeight) ? opts.macroWeight : 1.0;
  const eraWeight = Number.isFinite(opts.eraWeight) ? opts.eraWeight : 1.0;
  const secondaryWeight = Number.isFinite(opts.secondaryWeight) ? opts.secondaryWeight : 1.0;
  const coArtistWeight = Number.isFinite(opts.coArtistWeight) ? opts.coArtistWeight : 0.5;

  // Assemble unified weighted tag array preserving provenance
  const rawList = [];

  function pushEntries(collection, defaultIsGenre, defaultSource) {
    if (!collection) {
      return;
    }
    if (collection instanceof Map) {
      collection.forEach((val, key) => {
        rawList.push({
          name: key,
          weight: Number(val),
          isGenre: defaultIsGenre,
          source: defaultSource,
        });
      });
    } else if (Array.isArray(collection)) {
      for (let i = 0; i < collection.length; i += 1) {
        const item = collection[i];
        if (typeof item === 'string') {
          rawList.push({
            name: item,
            weight: 1,
            isGenre: defaultIsGenre,
            source: defaultSource,
          });
        } else if (item && typeof item === 'object') {
          rawList.push({
            name: item.name || item.tag || item.token || item.key || '',
            weight: Number.isFinite(item.weight) ? item.weight : undefined,
            score: Number.isFinite(item.score) ? item.score : undefined,
            count: Number.isFinite(item.count) ? item.count : undefined,
            isGenre: item.isGenre !== undefined ? item.isGenre : defaultIsGenre,
            source: item.source || defaultSource,
          });
        }
      }
    } else if (typeof collection === 'object') {
      const keys = Object.keys(collection);
      for (let i = 0; i < keys.length; i += 1) {
        rawList.push({
          name: keys[i],
          weight: Number(collection[keys[i]]),
          isGenre: defaultIsGenre,
          source: defaultSource,
        });
      }
    }
  }

  pushEntries(input.genres, true, '');
  pushEntries(input.tags, undefined, '');
  pushEntries(input.subgenres, true, '');
  pushEntries(input.userTags, false, '');
  pushEntries(input.deezerGenres, undefined, 'deezer');

  const sanitized = taxonomy.sanitizeWeightedTags(rawList, {
    umbrellaMultiplier: opts.umbrellaMultiplier,
  });

  // Never create era-only, area-only, or co:self vectors when no musical genres exist
  if (sanitized.tags.length === 0 && sanitized.macros.length === 0) {
    return {};
  }

  const doc = {};

  for (let i = 0; i < sanitized.tags.length; i += 1) {
    const t = sanitized.tags[i];
    const token = 'genre:' + t.name;
    if (isSafeKey(token) && t.weight * tagWeight > 0) {
      doc[token] = (doc[token] || 0) + t.weight * tagWeight;
    }
  }

  for (let i = 0; i < sanitized.macros.length; i += 1) {
    const m = sanitized.macros[i];
    const token = 'macro:' + m.name;
    if (isSafeKey(token) && m.weight * macroWeight > 0) {
      doc[token] = (doc[token] || 0) + m.weight * macroWeight;
    }
  }

  // Era tokens ONLY from valid release years (1920..2030)
  const relYear = input.releaseYear !== undefined && input.releaseYear !== null
    ? input.releaseYear
    : input.year;
  if (eraWeight > 0 && relYear !== undefined && relYear !== null) {
    const eraTokens = buildEraTokens(relYear);
    const eKeys = Object.keys(eraTokens);
    for (let i = 0; i < eKeys.length; i += 1) {
      doc[eKeys[i]] = (doc[eKeys[i]] || 0) + eraTokens[eKeys[i]] * eraWeight;
    }
  }

  // Low-weight secondary signals (area, non-Latin script, audio BPM/gain)
  if (secondaryWeight > 0) {
    const rawArea = input.area || input.country;
    if (typeof rawArea === 'string' && rawArea.trim()) {
      const areaKey = 'area:' + normalizeToken(rawArea);
      if (isSafeKey(areaKey)) {
        doc[areaKey] = (doc[areaKey] || 0) + 0.5 * secondaryWeight;
      }
    }

    const script =
      typeof input.script === 'string' && input.script
        ? input.script.toLowerCase()
        : input.textForScript
        ? taxonomy.detectScript(input.textForScript)
        : null;
    // Emit non-Latin scripts as disambiguators (avoid bridging English & Spanish on script:latin)
    if (script && script !== 'latin') {
      const scriptKey = 'script:' + script;
      if (isSafeKey(scriptKey)) {
        doc[scriptKey] = (doc[scriptKey] || 0) + 0.6 * secondaryWeight;
      }
    }

    if (Number.isFinite(input.bpm) && input.bpm > 0) {
      let bpmBucket = 'mid';
      if (input.bpm < 90) {
        bpmBucket = 'slow';
      } else if (input.bpm <= 118) {
        bpmBucket = 'mid';
      } else if (input.bpm <= 145) {
        bpmBucket = 'upbeat';
      } else {
        bpmBucket = 'fast';
      }
      doc['audio:bpm_' + bpmBucket] = (doc['audio:bpm_' + bpmBucket] || 0) + 0.4 * secondaryWeight;
    }

    if (Number.isFinite(input.gain)) {
      let gainBucket = 'normal';
      if (input.gain < -11) {
        gainBucket = 'quiet';
      } else if (input.gain <= -6) {
        gainBucket = 'normal';
      } else {
        gainBucket = 'loud';
      }
      doc['audio:gain_' + gainBucket] = (doc['audio:gain_' + gainBucket] || 0) + 0.3 * secondaryWeight;
    }
  }

  if (includeCoArtists && input.coArtists && coArtistWeight > 0) {
    const rawCo = normalizeTokenInput(input.coArtists);
    const coKeys = Object.keys(rawCo);
    for (let i = 0; i < coKeys.length; i += 1) {
      const rawKey = coKeys[i];
      const token = rawKey.indexOf('co:') === 0 ? rawKey : 'co:' + rawKey;
      if (!isSafeKey(token)) {
        continue;
      }
      const w = rawCo[rawKey] * coArtistWeight;
      if (Number.isFinite(w) && w > 0) {
        doc[token] = (doc[token] || 0) + w;
      }
    }
  }

  return doc;
}

/**
 * Legacy helper: build weighted feature tokens for an entity (track, album, or artist)
 * from its tags/genres, release year (decade bucket), and optional co-occurring artists.
 * Kept for backwards compatibility with existing callers/tests.
 *
 * @param {Object} params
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
    for (let i = 0; i < coKeys.length; i += 1) {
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

  for (let i = 0; i < docs.length; i += 1) {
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
    for (let j = 0; j < terms.length; j += 1) {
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
  for (let i = 0; i < dfTerms.length; i += 1) {
    const term = dfTerms[i];
    const count = df[term];
    if (count < minDf) {
      continue;
    }
    if (maxDfRatio < 1.0 && docCount >= 4 && count > maxDfCount) {
      continue;
    }
    idf[term] = Math.log((docCount + 1) / (count + 1)) + 1;
  }

  const vectors = {};
  for (let i = 0; i < parsedDocs.length; i += 1) {
    const { id, tfMap } = parsedDocs[i];
    const rawVec = {};
    const terms = Object.keys(tfMap);
    for (let j = 0; j < terms.length; j += 1) {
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

/**
 * Build block-normalized TF-IDF sparse vectors where each semantic namespace
 * (`genre:`, `macro:`, `era:`, `secondary`) is independently L2-normalized and
 * combined using square-root energy weights so each block contributes a
 * predictable, bounded share of cosine similarity (preventing rare secondary
 * or era tokens from ever swamping musical genre features).
 *
 * Empty docs or docs lacking musical genre/macro features produce `{}`.
 *
 * @param {Array<{ id: string, tokens: Map|Object|Array }>} docs
 * @param {Object} [options]
 * @param {boolean} [options.sublinearTf=true]
 * @param {number} [options.minDf=1]
 * @param {number} [options.maxDfRatio=0.85]
 * @param {Object} [options.blockWeights] - Cosine energy shares `{ genre, macro, era, secondary }`
 * @returns {{ vectors: Object<string, Object<string, number>>, idf: Object<string, number>, df: Object<string, number>, docCount: number }}
 */
function buildBlockNormalizedVectors(docs, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const sublinearTf = opts.sublinearTf !== false;
  const minDf = Number.isFinite(opts.minDf) && opts.minDf >= 1 ? Math.floor(opts.minDf) : 1;
  const maxDfRatio =
    Number.isFinite(opts.maxDfRatio) && opts.maxDfRatio > 0 && opts.maxDfRatio <= 1
      ? opts.maxDfRatio
      : 0.85;

  const bwInput = opts.blockWeights && typeof opts.blockWeights === 'object' ? opts.blockWeights : {};
  const blockWeights = {
    genre: Number.isFinite(bwInput.genre) && bwInput.genre >= 0 ? bwInput.genre : DEFAULT_BLOCK_WEIGHTS.genre,
    macro: Number.isFinite(bwInput.macro) && bwInput.macro >= 0 ? bwInput.macro : DEFAULT_BLOCK_WEIGHTS.macro,
    era: Number.isFinite(bwInput.era) && bwInput.era >= 0 ? bwInput.era : DEFAULT_BLOCK_WEIGHTS.era,
    secondary:
      Number.isFinite(bwInput.secondary) && bwInput.secondary >= 0
        ? Math.min(0.05, bwInput.secondary)
        : DEFAULT_BLOCK_WEIGHTS.secondary,
    other: Number.isFinite(bwInput.other) && bwInput.other >= 0 ? bwInput.other : DEFAULT_BLOCK_WEIGHTS.other,
  };

  if (!Array.isArray(docs) || docs.length === 0) {
    return { vectors: {}, idf: {}, df: {}, docCount: 0 };
  }

  const parsedDocs = [];
  const df = {};
  let activeGenreDocs = 0;

  for (let i = 0; i < docs.length; i += 1) {
    const doc = docs[i];
    if (!doc || doc.id === undefined || doc.id === null) {
      continue;
    }
    const id = String(doc.id);
    if (!isSafeKey(id)) {
      continue;
    }
    const tfMap = normalizeTokenInput(doc.tokens);
    const hasGenre = hasGenreFeatures(tfMap);
    parsedDocs.push({ id, tfMap, hasGenre });

    if (hasGenre) {
      activeGenreDocs += 1;
      const terms = Object.keys(tfMap);
      for (let j = 0; j < terms.length; j += 1) {
        const term = terms[j];
        df[term] = (Object.prototype.hasOwnProperty.call(df, term) ? df[term] : 0) + 1;
      }
    }
  }

  const docCount = parsedDocs.length;
  if (docCount === 0) {
    return { vectors: {}, idf: {}, df: {}, docCount: 0 };
  }

  const effectiveDocCount = Math.max(1, activeGenreDocs);
  const maxDfCount = Math.max(1, Math.floor(effectiveDocCount * maxDfRatio));
  const idf = {};
  const dfTerms = Object.keys(df);

  for (let i = 0; i < dfTerms.length; i += 1) {
    const term = dfTerms[i];
    const count = df[term];
    const block = classifyFeatureBlock(term);

    if (count < minDf) {
      continue;
    }
    // Only apply maxDfRatio pruning to genre tags (never prune macro or era buckets)
    if (
      block === 'genre' &&
      maxDfRatio < 1.0 &&
      effectiveDocCount >= 6 &&
      count > maxDfCount
    ) {
      continue;
    }
    idf[term] = Math.log((effectiveDocCount + 1) / (count + 1)) + 1;
  }

  const vectors = {};

  for (let i = 0; i < parsedDocs.length; i += 1) {
    const { id, tfMap, hasGenre } = parsedDocs[i];
    if (!hasGenre) {
      vectors[id] = {};
      continue;
    }

    const blocks = {
      genre: {},
      macro: {},
      era: {},
      secondary: {},
      other: {},
    };

    const terms = Object.keys(tfMap);
    for (let j = 0; j < terms.length; j += 1) {
      const term = terms[j];
      const rawTf = tfMap[term];
      if (!Number.isFinite(rawTf) || rawTf <= 0) {
        continue;
      }
      const block = classifyFeatureBlock(term);
      if (block === 'genre' || block === 'other') {
        if (!Object.prototype.hasOwnProperty.call(idf, term)) {
          continue;
        }
        const tf = sublinearTf ? Math.log1p(rawTf) : rawTf;
        const val = tf * idf[term];
        if (Number.isFinite(val) && val > 0) {
          blocks[block][term] = val;
        }
      } else if (block === 'macro') {
        const val = Math.log1p(rawTf) * (idf[term] || 1);
        if (Number.isFinite(val) && val > 0) {
          blocks.macro[term] = val;
        }
      } else {
        // Era & secondary keep raw relative weights inside their independently normalized blocks
        blocks[block][term] = rawTf;
      }
    }

    // Require at least one surviving genre/macro/other dimension
    if (
      norm(blocks.genre) <= 0 &&
      norm(blocks.macro) <= 0 &&
      norm(blocks.other) <= 0
    ) {
      vectors[id] = {};
      continue;
    }

    const combined = {};
    const blockNames = ['genre', 'macro', 'era', 'secondary', 'other'];
    for (let b = 0; b < blockNames.length; b += 1) {
      const bName = blockNames[b];
      const bw = blockWeights[bName];
      if (bw <= 0) {
        continue;
      }
      const unitBlock = l2Normalize(blocks[bName]);
      if (norm(unitBlock) > 0) {
        addScaled(combined, unitBlock, Math.sqrt(bw));
      }
    }

    vectors[id] = l2Normalize(combined);
  }

  return { vectors, idf, df, docCount };
}

module.exports = {
  DEFAULT_BLOCK_WEIGHTS,
  dot,
  norm,
  l2Normalize,
  cosineSimilarity,
  genreSimilarity,
  hasGenreFeatures,
  addScaled,
  centroid,
  blendVectors,
  buildTfIdfVectors,
  buildBlockNormalizedVectors,
  buildEntityFeatureDoc,
  buildEntityFeatures,
  normalizeToken,
  parseYear,
  yearToDecade,
  yearToEra,
  buildEraTokens,
};
