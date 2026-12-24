'use strict';

/**
 * Deterministic Spherical K-Means clustering and discriminative cluster naming.
 *
 * Operates on weighted L2-normalized sparse vectors using cosine distance
 * d(x, c) = 1 - cos(x, c), deterministic k-means++ seeding, empty-cluster
 * recovery, and TF-IDF + exclusivity tag naming.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const {
  cosineSimilarity,
  l2Normalize,
  norm,
  centroid,
  normalizeToken,
} = require('./vectors');

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

const DEFAULT_STOPWORDS = new Set([
  'seen live',
  'favorites',
  'favourite',
  'favourites',
  'favorite',
  'my top songs',
  'albums i own',
  'under 2000 listeners',
  'awesome',
  'love',
  'amazing',
  'beautiful',
  'good',
  'great',
  'best',
  'music',
  'all',
  'spotify',
  'check out',
  'to listen',
  'chillout',
  'male vocalists',
  'female vocalists',
  'singer-songwriter',
]);

const SPECIAL_TAG_CASING = {
  'r&b': 'R&B',
  rnb: 'R&B',
  'd&b': 'D&B',
  dnb: 'DnB',
  edm: 'EDM',
  idm: 'IDM',
  ebm: 'EBM',
  ost: 'OST',
  mpb: 'MPB',
  aor: 'AOR',
  uk: 'UK',
  us: 'US',
  usa: 'USA',
  nyc: 'NYC',
  la: 'LA',
  'lo-fi': 'Lo-Fi',
  lofi: 'Lo-Fi',
  'hip-hop': 'Hip-Hop',
  'hip hop': 'Hip-Hop',
  'trip-hop': 'Trip-Hop',
  'k-pop': 'K-Pop',
  'j-pop': 'J-Pop',
  'j-rock': 'J-Rock',
  'c-pop': 'C-Pop',
  'nu-metal': 'Nu-Metal',
  'alt-rock': 'Alt-Rock',
  'synth-pop': 'Synth-Pop',
  'post-punk': 'Post-Punk',
  'post-rock': 'Post-Rock',
  'drum and bass': 'Drum & Bass',
  'rock and roll': 'Rock & Roll',
  'rock n roll': 'Rock & Roll',
  'rhythm and blues': 'Rhythm & Blues',
};

const SPECIAL_WORD_CASING = {
  uk: 'UK',
  us: 'US',
  usa: 'USA',
  nyc: 'NYC',
  edm: 'EDM',
  idm: 'IDM',
  ebm: 'EBM',
  mpb: 'MPB',
  ost: 'OST',
  'r&b': 'R&B',
  'd&b': 'D&B',
  dnb: 'DnB',
  'lo-fi': 'Lo-Fi',
  lofi: 'Lo-Fi',
  '&': '&',
};

const ROMAN_NUMERALS = ['', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'];

/**
 * Deterministic Mulberry32 PRNG returning floats in [0, 1).
 * @param {number} seed
 * @returns {function(): number}
 */
function createRng(seed) {
  let state = (Number.isFinite(seed) ? Math.floor(seed) : 42) >>> 0;
  if (state === 0) {
    state = 0x9e3779b9;
  }
  return function nextRandom() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Cosine distance in [0, 2], clamped cleanly at >= 0.
 * @param {Object<string, number>} a
 * @param {Object<string, number>} b
 * @returns {number}
 */
function cosineDistance(a, b) {
  const sim = cosineSimilarity(a, b);
  const d = 1 - sim;
  return d < 0 ? 0 : d;
}

/**
 * Deterministic k-means++ centroid initialization using weighted squared cosine
 * distance D(x)^2 * weight.
 * @param {Array<{ normVec: Object<string, number>, weight: number }>} entries
 * @param {number} k
 * @param {function(): number} rng
 * @returns {Array<Object<string, number>>}
 */
function initKMeansPlusPlus(entries, k, rng) {
  const n = entries.length;
  const chosenIndices = new Set();
  const centroids = [];

  // 1. Choose first centroid weighted by item weight (deterministic PRNG).
  let totalWeight = 0;
  for (let i = 0; i < n; i++) {
    totalWeight += entries[i].weight;
  }
  let target = rng() * totalWeight;
  let firstIdx = 0;
  let cumulative = 0;
  for (let i = 0; i < n; i++) {
    cumulative += entries[i].weight;
    if (cumulative >= target) {
      firstIdx = i;
      break;
    }
  }
  chosenIndices.add(firstIdx);
  centroids.push(entries[firstIdx].normVec);

  // Track minimum cosine distance to any chosen centroid for each item.
  const minDistances = new Array(n);
  for (let i = 0; i < n; i++) {
    minDistances[i] = cosineDistance(entries[i].normVec, centroids[0]);
  }

  // 2. Choose remaining k - 1 centroids proportional to weight * D(x)^2.
  for (let c = 1; c < k; c++) {
    let sumProb = 0;
    const probs = new Array(n);
    for (let i = 0; i < n; i++) {
      if (chosenIndices.has(i)) {
        probs[i] = 0;
        continue;
      }
      const d = minDistances[i];
      const p = entries[i].weight * d * d;
      probs[i] = Number.isFinite(p) && p > 0 ? p : 0;
      sumProb += probs[i];
    }

    if (sumProb <= 1e-15) {
      // Remaining vectors are identical in direction to existing centroids.
      break;
    }

    const r = rng() * sumProb;
    let acc = 0;
    let nextIdx = -1;
    for (let i = 0; i < n; i++) {
      if (probs[i] <= 0) {
        continue;
      }
      acc += probs[i];
      if (acc >= r) {
        nextIdx = i;
        break;
      }
    }
    if (nextIdx === -1) {
      // Fallback for floating-point edge: pick highest-prob unchosen index.
      let bestP = -1;
      for (let i = 0; i < n; i++) {
        if (!chosenIndices.has(i) && probs[i] > bestP) {
          bestP = probs[i];
          nextIdx = i;
        }
      }
    }
    if (nextIdx === -1) {
      break;
    }

    chosenIndices.add(nextIdx);
    const newCentroid = entries[nextIdx].normVec;
    centroids.push(newCentroid);

    for (let i = 0; i < n; i++) {
      const d = cosineDistance(entries[i].normVec, newCentroid);
      if (d < minDistances[i]) {
        minDistances[i] = d;
      }
    }
  }

  return centroids;
}

/**
 * Run one deterministic pass of Spherical K-Means on valid normalized entries.
 * @param {Array<{ item: Object, id: string, normVec: Object<string, number>, weight: number }>} entries
 * @param {number} k
 * @param {number} maxIterations
 * @param {number} tolerance
 * @param {number} seed
 * @returns {{ centroids: Array<Object<string, number>>, assignArr: Array<number>, inertia: number, iterations: number }}
 */
function runSingleKMeans(entries, k, maxIterations, tolerance, seed) {
  const rng = createRng(seed);
  let centroids = initKMeansPlusPlus(entries, k, rng);
  const effectiveK = centroids.length;
  const n = entries.length;

  let assignArr = new Array(n).fill(-1);
  let iterations = 0;

  for (let iter = 0; iter < maxIterations; iter++) {
    iterations = iter + 1;
    let changed = false;

    const clusterMembers = new Array(effectiveK);
    for (let c = 0; c < effectiveK; c++) {
      clusterMembers[c] = [];
    }

    // Assignment step: assign each item to centroid maximizing cosine similarity.
    const nextAssign = new Array(n);
    const itemSims = new Array(n);
    for (let i = 0; i < n; i++) {
      const vec = entries[i].normVec;
      let bestCluster = 0;
      let bestSim = -Infinity;
      for (let c = 0; c < effectiveK; c++) {
        const sim = cosineSimilarity(vec, centroids[c]);
        if (sim > bestSim) {
          bestSim = sim;
          bestCluster = c;
        }
      }
      nextAssign[i] = bestCluster;
      itemSims[i] = bestSim;
      clusterMembers[bestCluster].push(i);
      if (nextAssign[i] !== assignArr[i]) {
        changed = true;
      }
    }

    // Empty-cluster recovery: steal the farthest point from a multi-item cluster.
    for (let c = 0; c < effectiveK; c++) {
      if (clusterMembers[c].length > 0) {
        continue;
      }
      let farthestIdx = -1;
      let farthestDist = 1e-12;
      let farthestWeight = -1;
      for (let i = 0; i < n; i++) {
        const srcCluster = nextAssign[i];
        if (clusterMembers[srcCluster].length < 2) {
          continue;
        }
        const dist = Math.max(0, 1 - itemSims[i]);
        if (
          dist > farthestDist ||
          (dist === farthestDist && entries[i].weight > farthestWeight)
        ) {
          farthestDist = dist;
          farthestWeight = entries[i].weight;
          farthestIdx = i;
        }
      }
      if (farthestIdx !== -1) {
        const oldCluster = nextAssign[farthestIdx];
        const pos = clusterMembers[oldCluster].indexOf(farthestIdx);
        if (pos !== -1) {
          clusterMembers[oldCluster].splice(pos, 1);
        }
        nextAssign[farthestIdx] = c;
        itemSims[farthestIdx] = 1;
        clusterMembers[c].push(farthestIdx);
        changed = true;
      }
    }

    assignArr = nextAssign;

    // Update step: recompute weighted L2-normalized centroids.
    const newCentroids = new Array(effectiveK);
    let maxShift = 0;
    for (let c = 0; c < effectiveK; c++) {
      const members = clusterMembers[c];
      if (members.length === 0) {
        newCentroids[c] = centroids[c];
        continue;
      }
      const vecs = new Array(members.length);
      const weights = new Array(members.length);
      for (let m = 0; m < members.length; m++) {
        const idx = members[m];
        vecs[m] = entries[idx].normVec;
        weights[m] = entries[idx].weight;
      }
      const updated = centroid(vecs, weights);
      newCentroids[c] = norm(updated) > 0 ? updated : centroids[c];
      const shift = cosineDistance(centroids[c], newCentroids[c]);
      if (shift > maxShift) {
        maxShift = shift;
      }
    }

    centroids = newCentroids;

    if (!changed || maxShift < tolerance) {
      break;
    }
  }

  // Compute total spherical distortion (weighted sum of 1 - cos(x, c)).
  let inertia = 0;
  for (let i = 0; i < n; i++) {
    const c = assignArr[i];
    const dist = cosineDistance(entries[i].normVec, centroids[c]);
    inertia += entries[i].weight * dist;
  }

  return {
    centroids,
    assignArr,
    inertia: Number.isFinite(inertia) ? inertia : 0,
    iterations,
  };
}

/**
 * Spherical K-Means clustering on weighted L2-normalized sparse vectors.
 *
 * @param {Array<{ id: string, vector: Object<string, number>, weight?: number }>} items
 * @param {number} k - Desired number of clusters
 * @param {Object} [options]
 * @param {number} [options.maxIterations=50]
 * @param {number} [options.tolerance=1e-4]
 * @param {number} [options.seed=42]
 * @param {number} [options.restarts=1] - Number of deterministic k-means++ restarts
 * @returns {{
 *   clusters: Array<{ index: number, items: Array<Object>, itemIds: Array<string>, centroid: Object<string, number>, totalWeight: number, size: number }>,
 *   centroids: Array<Object<string, number>>,
 *   assignments: Object<string, number>,
 *   inertia: number,
 *   iterations: number
 * }}
 */
function sphericalKMeans(items, k, options) {
  const empty = {
    clusters: [],
    centroids: [],
    assignments: {},
    inertia: 0,
    iterations: 0,
  };

  if (!Array.isArray(items) || items.length === 0) {
    return empty;
  }
  const requestedK = Number.isFinite(k) ? Math.floor(k) : 0;
  if (requestedK <= 0) {
    return empty;
  }

  const opts = options && typeof options === 'object' ? options : {};
  const maxIterations =
    Number.isFinite(opts.maxIterations) && opts.maxIterations >= 1
      ? Math.floor(opts.maxIterations)
      : 50;
  const tolerance =
    Number.isFinite(opts.tolerance) && opts.tolerance >= 0 ? opts.tolerance : 1e-4;
  const seed = Number.isFinite(opts.seed) ? Math.floor(opts.seed) : 42;
  const restarts =
    Number.isFinite(opts.restarts) && opts.restarts >= 1
      ? Math.min(20, Math.floor(opts.restarts))
      : 1;

  const validEntries = [];
  const zeroEntries = [];

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const id = item.id !== undefined && item.id !== null ? String(item.id) : String(i);
    const weight =
      Number.isFinite(item.weight) && item.weight > 0 ? item.weight : 1;
    const normVec = l2Normalize(item.vector);
    if (norm(normVec) > 0) {
      validEntries.push({ item, id, normVec, weight });
    } else {
      zeroEntries.push({ item, id, normVec: {}, weight });
    }
  }

  if (validEntries.length === 0) {
    if (zeroEntries.length === 0) {
      return empty;
    }
    // All vectors have zero norm: return one deterministic cluster without NaN.
    const allItems = zeroEntries.map((e) => e.item);
    const allIds = zeroEntries.map((e) => e.id);
    let totalW = 0;
    const assignments = {};
    for (let i = 0; i < zeroEntries.length; i++) {
      totalW += zeroEntries[i].weight;
      if (!UNSAFE_KEYS.has(zeroEntries[i].id)) {
        assignments[zeroEntries[i].id] = 0;
      }
    }
    return {
      clusters: [
        {
          index: 0,
          items: allItems,
          itemIds: allIds,
          centroid: {},
          totalWeight: totalW,
          size: allItems.length,
        },
      ],
      centroids: [{}],
      assignments,
      inertia: 0,
      iterations: 0,
    };
  }

  const clampedK = Math.min(requestedK, validEntries.length);

  let bestRun = null;
  for (let r = 0; r < restarts; r++) {
    const runSeed = seed + r * 9973;
    const result = runSingleKMeans(validEntries, clampedK, maxIterations, tolerance, runSeed);
    if (bestRun === null || result.inertia < bestRun.inertia) {
      bestRun = result;
    }
  }

  // Group non-empty clusters.
  const rawClusters = [];
  for (let c = 0; c < bestRun.centroids.length; c++) {
    rawClusters.push({
      items: [],
      itemIds: [],
      centroid: bestRun.centroids[c],
      totalWeight: 0,
      minId: null,
    });
  }

  for (let i = 0; i < validEntries.length; i++) {
    const c = bestRun.assignArr[i];
    const entry = validEntries[i];
    const bucket = rawClusters[c];
    bucket.items.push(entry.item);
    bucket.itemIds.push(entry.id);
    bucket.totalWeight += entry.weight;
    if (bucket.minId === null || entry.id < bucket.minId) {
      bucket.minId = entry.id;
    }
  }

  const nonEmpty = rawClusters.filter((cl) => cl.items.length > 0);

  // Deterministic ordering: largest totalWeight first, tie-break by smallest member id.
  nonEmpty.sort((a, b) => {
    if (b.totalWeight !== a.totalWeight) {
      return b.totalWeight - a.totalWeight;
    }
    const idA = a.minId || '';
    const idB = b.minId || '';
    return idA < idB ? -1 : idA > idB ? 1 : 0;
  });

  // Attach zero-norm fallback items to cluster 0 (without altering its centroid).
  if (zeroEntries.length > 0 && nonEmpty.length > 0) {
    for (let i = 0; i < zeroEntries.length; i++) {
      nonEmpty[0].items.push(zeroEntries[i].item);
      nonEmpty[0].itemIds.push(zeroEntries[i].id);
      nonEmpty[0].totalWeight += zeroEntries[i].weight;
    }
  }

  const clusters = [];
  const centroids = [];
  const assignments = {};

  for (let idx = 0; idx < nonEmpty.length; idx++) {
    const cl = nonEmpty[idx];
    clusters.push({
      index: idx,
      items: cl.items,
      itemIds: cl.itemIds,
      centroid: cl.centroid,
      totalWeight: cl.totalWeight,
      size: cl.items.length,
    });
    centroids.push(cl.centroid);
    for (let j = 0; j < cl.itemIds.length; j++) {
      const id = cl.itemIds[j];
      if (!UNSAFE_KEYS.has(id)) {
        assignments[id] = idx;
      }
    }
  }

  return {
    clusters,
    centroids,
    assignments,
    inertia: bestRun.inertia,
    iterations: bestRun.iterations,
  };
}

/**
 * Format a normalized lowercase tag string into a clean human-readable title label.
 * @param {string} rawTag
 * @returns {string}
 */
function formatTagLabel(rawTag) {
  const clean = normalizeToken(rawTag);
  if (!clean) {
    return '';
  }
  if (Object.prototype.hasOwnProperty.call(SPECIAL_TAG_CASING, clean)) {
    return SPECIAL_TAG_CASING[clean];
  }

  const words = clean.split(' ');
  const formatted = new Array(words.length);
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (Object.prototype.hasOwnProperty.call(SPECIAL_WORD_CASING, w)) {
      formatted[i] = SPECIAL_WORD_CASING[w];
    } else if (w.indexOf('-') !== -1) {
      const parts = w.split('-');
      const capParts = parts.map((p) => {
        if (!p) {
          return '';
        }
        if (Object.prototype.hasOwnProperty.call(SPECIAL_WORD_CASING, p)) {
          return SPECIAL_WORD_CASING[p];
        }
        return p.charAt(0).toUpperCase() + p.slice(1);
      });
      formatted[i] = capParts.join('-');
    } else {
      formatted[i] = w.charAt(0).toUpperCase() + w.slice(1);
    }
  }
  return formatted.join(' ');
}

/**
 * Format a decade token like "decade:1990s" into a concise prefix ("90s", "2000s").
 * @param {string} decadeToken
 * @returns {string|null}
 */
function formatDecadePrefix(decadeToken) {
  if (typeof decadeToken !== 'string') {
    return null;
  }
  const match = decadeToken.match(/^decade:(\d{4})s$/);
  if (!match) {
    return null;
  }
  const year = parseInt(match[1], 10);
  if (year >= 1950 && year <= 1999) {
    return String(year - 1900) + 's';
  }
  return match[1] + 's';
}

/**
 * Parse tags for a single entity from Map, Object, or Array format.
 * @param {Map|Object|Array|null|undefined} raw
 * @returns {Object<string, number>}
 */
function parseEntityTagMap(raw) {
  const out = {};
  if (!raw) {
    return out;
  }

  function add(k, w) {
    const key = normalizeToken(k);
    if (!key || UNSAFE_KEYS.has(key)) {
      return;
    }
    const weight = Number.isFinite(w) && w > 0 ? w : 1;
    out[key] = (Object.prototype.hasOwnProperty.call(out, key) ? out[key] : 0) + weight;
  }

  if (raw instanceof Map) {
    raw.forEach((v, k) => add(k, Number(v)));
    return out;
  }
  if (Array.isArray(raw)) {
    for (let i = 0; i < raw.length; i++) {
      const entry = raw[i];
      if (typeof entry === 'string') {
        add(entry, 1);
      } else if (entry && typeof entry === 'object') {
        const key = entry.tag || entry.name || entry.token || entry.key || '';
        let w = 1;
        if (Number.isFinite(entry.weight) && entry.weight > 0) {
          w = entry.weight;
        } else if (Number.isFinite(entry.count) && entry.count > 0) {
          w = Math.log1p(entry.count);
        }
        add(key, w);
      }
    }
    return out;
  }
  if (typeof raw === 'object') {
    const keys = Object.keys(raw);
    for (let i = 0; i < keys.length; i++) {
      add(keys[i], Number(raw[keys[i]]));
    }
  }
  return out;
}

/**
 * Lookup entity tags from a Map or plain Object.
 * @param {Map|Object} entityTags
 * @param {string} id
 * @returns {Object<string, number>}
 */
function lookupEntityTags(entityTags, id) {
  if (!entityTags || id === undefined || id === null) {
    return {};
  }
  const key = String(id);
  if (entityTags instanceof Map) {
    return parseEntityTagMap(entityTags.get(key));
  }
  if (typeof entityTags === 'object' && Object.prototype.hasOwnProperty.call(entityTags, key)) {
    return parseEntityTagMap(entityTags[key]);
  }
  return {};
}

/**
 * Lookup document frequency for a tag from Map or plain Object.
 * @param {Map|Object|null|undefined} dfMap
 * @param {string} tag
 * @returns {number}
 */
function lookupDf(dfMap, tag) {
  if (!dfMap) {
    return 0;
  }
  if (dfMap instanceof Map) {
    const v = dfMap.get(tag);
    return Number.isFinite(v) && v > 0 ? v : 0;
  }
  if (typeof dfMap === 'object' && Object.prototype.hasOwnProperty.call(dfMap, tag)) {
    const v = dfMap[tag];
    return Number.isFinite(v) && v > 0 ? v : 0;
  }
  return 0;
}

/**
 * Extract normalized member list `{ id, weight }` from a cluster entry.
 * @param {Object|Array} cluster
 * @returns {Array<{ id: string, weight: number }>}
 */
function extractClusterMembers(cluster) {
  if (Array.isArray(cluster)) {
    return cluster.map((entry) => {
      if (entry && typeof entry === 'object') {
        return {
          id: String(entry.id),
          weight: Number.isFinite(entry.weight) && entry.weight > 0 ? entry.weight : 1,
        };
      }
      return { id: String(entry), weight: 1 };
    });
  }
  if (cluster && typeof cluster === 'object') {
    if (Array.isArray(cluster.items)) {
      return cluster.items.map((entry) => {
        if (entry && typeof entry === 'object') {
          return {
            id: String(entry.id),
            weight: Number.isFinite(entry.weight) && entry.weight > 0 ? entry.weight : 1,
          };
        }
        return { id: String(entry), weight: 1 };
      });
    }
    if (Array.isArray(cluster.itemIds)) {
      return cluster.itemIds.map((id) => ({ id: String(id), weight: 1 }));
    }
  }
  return [];
}

/**
 * Automatically name each cluster from its most discriminative tags using
 * cluster-vs-global TF-IDF and cluster exclusivity, guaranteeing unique,
 * clean human-readable titles (e.g. "Indie Rock & Dream Pop", "90s Boom Bap & Jazz Rap").
 *
 * @param {Array<Object|Array>} clusters - Output clusters from sphericalKMeans or arrays of IDs
 * @param {Object<string, Array|Object|Map>|Map} entityTags - Map of entityId -> tags
 * @param {Object<string, number>|Map} [globalTagDf] - Global document frequency per tag
 * @param {Object} [options]
 * @param {number} [options.totalDocs] - Total corpus document count for IDF
 * @param {number} [options.topTagCount=5] - Number of top tags returned per cluster
 * @param {Array<string>} [options.excludePrefixes=['co:']]
 * @param {Set<string>|Array<string>} [options.stopwords]
 * @returns {Array<{ index: number, name: string, title: string, topTags: Array<string>, decade: string|null, scoredTags: Array<{ tag: string, score: number }> }>}
 */
function nameClusters(clusters, entityTags, globalTagDf, options) {
  if (!Array.isArray(clusters) || clusters.length === 0) {
    return [];
  }

  const opts = options && typeof options === 'object' ? options : {};
  const topTagCount =
    Number.isFinite(opts.topTagCount) && opts.topTagCount >= 1
      ? Math.floor(opts.topTagCount)
      : 5;
  const excludePrefixes = Array.isArray(opts.excludePrefixes)
    ? opts.excludePrefixes
    : ['co:'];

  const stopwords = new Set(DEFAULT_STOPWORDS);
  if (opts.stopwords) {
    const extra = opts.stopwords instanceof Set ? Array.from(opts.stopwords) : opts.stopwords;
    if (Array.isArray(extra)) {
      for (let i = 0; i < extra.length; i++) {
        const s = normalizeToken(extra[i]);
        if (s) {
          stopwords.add(s);
        }
      }
    }
  }

  // Gather per-cluster tag statistics and global counts across clustered items.
  const clusterStats = [];
  const computedGlobalDf = {};
  const globalDecadeCounts = {};
  let totalClusteredDocs = 0;
  let totalDocsWithDecade = 0;

  for (let c = 0; c < clusters.length; c++) {
    const members = extractClusterMembers(clusters[c]);
    const tagWeightSum = {};
    const tagDocCount = {};
    const decadeDocCount = {};
    let clusterTotalWeight = 0;
    let clusterDocsWithDecade = 0;

    for (let m = 0; m < members.length; m++) {
      const { id, weight } = members[m];
      clusterTotalWeight += weight;
      totalClusteredDocs += 1;

      const tMap = lookupEntityTags(entityTags, id);
      const tKeys = Object.keys(tMap);
      let hasDecade = false;

      for (let j = 0; j < tKeys.length; j++) {
        const tag = tKeys[j];
        let excluded = false;
        for (let p = 0; p < excludePrefixes.length; p++) {
          if (tag.indexOf(excludePrefixes[p]) === 0) {
            excluded = true;
            break;
          }
        }
        if (excluded) {
          continue;
        }

        computedGlobalDf[tag] =
          (Object.prototype.hasOwnProperty.call(computedGlobalDf, tag)
            ? computedGlobalDf[tag]
            : 0) + 1;

        if (tag.indexOf('decade:') === 0) {
          hasDecade = true;
          decadeDocCount[tag] =
            (Object.prototype.hasOwnProperty.call(decadeDocCount, tag)
              ? decadeDocCount[tag]
              : 0) + 1;
          globalDecadeCounts[tag] =
            (Object.prototype.hasOwnProperty.call(globalDecadeCounts, tag)
              ? globalDecadeCounts[tag]
              : 0) + 1;
          continue;
        }

        const w = tMap[tag] * weight;
        tagWeightSum[tag] =
          (Object.prototype.hasOwnProperty.call(tagWeightSum, tag)
            ? tagWeightSum[tag]
            : 0) + w;
        tagDocCount[tag] =
          (Object.prototype.hasOwnProperty.call(tagDocCount, tag)
            ? tagDocCount[tag]
            : 0) + 1;
      }

      if (hasDecade) {
        clusterDocsWithDecade += 1;
        totalDocsWithDecade += 1;
      }
    }

    clusterStats.push({
      index:
        clusters[c] && typeof clusters[c] === 'object' && Number.isFinite(clusters[c].index)
          ? clusters[c].index
          : c,
      size: members.length,
      totalWeight: clusterTotalWeight > 0 ? clusterTotalWeight : 1,
      tagWeightSum,
      tagDocCount,
      decadeDocCount,
      clusterDocsWithDecade,
    });
  }

  let totalDocs =
    Number.isFinite(opts.totalDocs) && opts.totalDocs > 0 ? opts.totalDocs : 0;
  if (totalDocs <= 0) {
    if (entityTags instanceof Map) {
      totalDocs = Math.max(entityTags.size, totalClusteredDocs);
    } else if (entityTags && typeof entityTags === 'object') {
      totalDocs = Math.max(Object.keys(entityTags).length, totalClusteredDocs);
    } else {
      totalDocs = Math.max(1, totalClusteredDocs);
    }
  }

  // Score tags per cluster using smoothed TF-IDF + cluster exclusivity.
  const clusterRankings = clusterStats.map((stat) => {
    const tags = Object.keys(stat.tagWeightSum);
    const scored = [];
    const fallbackStopwords = [];

    for (let i = 0; i < tags.length; i++) {
      const tag = tags[i];
      const tf = stat.tagWeightSum[tag] / stat.totalWeight;
      const extDf = lookupDf(globalTagDf, tag);
      const localGlobalDf = Object.prototype.hasOwnProperty.call(computedGlobalDf, tag)
        ? computedGlobalDf[tag]
        : stat.tagDocCount[tag];
      const df = Math.max(extDf, localGlobalDf, 1);

      const idf = Math.log((totalDocs + 1) / (df + 1)) + 1;
      // Exclusivity: fraction of this tag's clustered occurrences that fall inside this cluster.
      const exclusivity =
        localGlobalDf > 0 ? stat.tagDocCount[tag] / localGlobalDf : 1;
      // Coverage within cluster prevents a single outlier item's rare tag from hijacking a big cluster.
      const coverage =
        stat.size > 0 ? stat.tagDocCount[tag] / stat.size : 1;

      const score = tf * idf * (0.65 + 0.35 * exclusivity) * (0.5 + 0.5 * Math.sqrt(coverage));
      if (!Number.isFinite(score) || score <= 0) {
        continue;
      }

      if (stopwords.has(tag)) {
        fallbackStopwords.push({ tag, score: score * 0.25 });
      } else {
        scored.push({ tag, score });
      }
    }

    const candidates = scored.length > 0 ? scored : fallbackStopwords;
    candidates.sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0;
    });

    // Determine whether this cluster has a distinctive dominant decade.
    let dominantDecade = null;
    if (stat.clusterDocsWithDecade > 0) {
      const dKeys = Object.keys(stat.decadeDocCount);
      let bestDecade = null;
      let bestCount = 0;
      for (let i = 0; i < dKeys.length; i++) {
        const dk = dKeys[i];
        const cnt = stat.decadeDocCount[dk];
        if (cnt > bestCount || (cnt === bestCount && bestDecade && dk < bestDecade)) {
          bestCount = cnt;
          bestDecade = dk;
        }
      }
      if (bestDecade) {
        const clusterShare = bestCount / stat.clusterDocsWithDecade;
        const globalShare =
          totalDocsWithDecade > 0
            ? (globalDecadeCounts[bestDecade] || bestCount) / totalDocsWithDecade
            : 1;
        const isDistinctive =
          clusterShare >= 0.5 &&
          ((clusters.length > 1 && clusterShare >= globalShare * 1.2 && globalShare < 0.85) ||
            (clusters.length === 1 && clusterShare >= 0.75));
        if (isDistinctive) {
          dominantDecade = formatDecadePrefix(bestDecade);
        }
      }
    }

    return {
      index: stat.index,
      scoredTags: candidates,
      dominantDecade,
    };
  });

  // Assign unique clean titles across all clusters.
  const usedTitles = new Set();
  const results = [];

  for (let i = 0; i < clusterRankings.length; i++) {
    const info = clusterRankings[i];
    const topScored = info.scoredTags.slice(0, Math.max(topTagCount, 5));
    const labels = topScored.map((s) => formatTagLabel(s.tag)).filter(Boolean);

    // Deduplicate identical formatted labels (e.g. "hip-hop" and "hip hop").
    const uniqueLabels = [];
    const seenLabel = new Set();
    for (let j = 0; j < labels.length; j++) {
      const lower = labels[j].toLowerCase();
      if (!seenLabel.has(lower)) {
        seenLabel.add(lower);
        uniqueLabels.push(labels[j]);
      }
    }

    const prefix = info.dominantDecade ? info.dominantDecade + ' ' : '';
    const candidateNames = [];

    if (uniqueLabels.length >= 2) {
      candidateNames.push(prefix + uniqueLabels[0] + ' & ' + uniqueLabels[1]);
      if (uniqueLabels.length >= 3) {
        candidateNames.push(prefix + uniqueLabels[0] + ' & ' + uniqueLabels[2]);
        candidateNames.push(prefix + uniqueLabels[1] + ' & ' + uniqueLabels[2]);
      }
      if (uniqueLabels.length >= 4) {
        candidateNames.push(prefix + uniqueLabels[0] + ' & ' + uniqueLabels[3]);
        candidateNames.push(prefix + uniqueLabels[2] + ' & ' + uniqueLabels[3]);
      }
      if (prefix) {
        candidateNames.push(uniqueLabels[0] + ' & ' + uniqueLabels[1]);
      }
      candidateNames.push(prefix + uniqueLabels[0] + ' Mix');
    } else if (uniqueLabels.length === 1) {
      candidateNames.push(prefix + uniqueLabels[0]);
      candidateNames.push(prefix + uniqueLabels[0] + ' Mix');
    } else if (info.dominantDecade) {
      candidateNames.push(info.dominantDecade + ' Mix');
    } else {
      candidateNames.push('Taste Mix ' + (i + 1));
    }

    let chosen = null;
    for (let j = 0; j < candidateNames.length; j++) {
      const cand = candidateNames[j].trim();
      const key = cand.toLowerCase();
      if (cand && !usedTitles.has(key)) {
        chosen = cand;
        usedTitles.add(key);
        break;
      }
    }

    if (!chosen) {
      const base = candidateNames[0] || 'Taste Mix';
      for (let suffixIdx = 1; suffixIdx < 100; suffixIdx++) {
        const suffix =
          suffixIdx < ROMAN_NUMERALS.length
            ? ' ' + ROMAN_NUMERALS[suffixIdx]
            : ' #' + (suffixIdx + 1);
        const attempt = base + suffix;
        const key = attempt.toLowerCase();
        if (!usedTitles.has(key)) {
          chosen = attempt;
          usedTitles.add(key);
          break;
        }
      }
    }

    const topTags = info.scoredTags.slice(0, topTagCount).map((s) => s.tag);
    results.push({
      index: info.index,
      name: chosen,
      title: chosen,
      topTags,
      decade: info.dominantDecade,
      scoredTags: info.scoredTags.slice(0, topTagCount),
    });
  }

  return results;
}

module.exports = {
  sphericalKMeans,
  nameClusters,
  formatTagLabel,
  createRng,
};
