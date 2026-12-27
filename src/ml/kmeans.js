'use strict';

/**
 * Outlier-rejecting, adaptive Spherical K-Means clustering and honest
 * release-era discriminative cluster/mix naming.
 *
 * Operates on weighted L2-normalized sparse vectors using genre-pure cosine
 * similarity, deterministic k-means++ seeding, outlier rejection, adaptive
 * over-cluster -> merge -> prune -> top-k selection, and taxonomy-backed
 * naming with strict release-year era qualification.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible.
 */

const {
  cosineSimilarity,
  genreSimilarity,
  hasGenreFeatures,
  l2Normalize,
  norm,
  centroid,
  parseYear,
} = require('./vectors');
const taxonomy = require('./taxonomy');

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const ROMAN_NUMERALS = ['', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'];

const DEFAULT_MIN_ASSIGN_SIM = 0.3;
const DEFAULT_MERGE_THRESHOLD = 0.5;
const DEFAULT_MIN_COHERENCE = 0.35;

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
 * Cosine/genre distance in [0, 2], clamped cleanly at >= 0.
 * @param {Object<string, number>} a
 * @param {Object<string, number>} b
 * @param {function} simFn
 * @returns {number}
 */
function similarityDistance(a, b, simFn) {
  const sim = simFn(a, b);
  const d = 1 - sim;
  return d < 0 ? 0 : d;
}

/**
 * Deterministic k-means++ centroid initialization using weighted squared
 * distance D(x)^2 * weight.
 * @param {Array<{ normVec: Object<string, number>, weight: number }>} entries
 * @param {number} k
 * @param {function(): number} rng
 * @param {function} simFn
 * @returns {Array<Object<string, number>>}
 */
function initKMeansPlusPlus(entries, k, rng, simFn) {
  const n = entries.length;
  const chosenIndices = new Set();
  const centroids = [];

  // 1. Choose first centroid weighted by item weight (deterministic PRNG).
  let totalWeight = 0;
  for (let i = 0; i < n; i += 1) {
    totalWeight += entries[i].weight;
  }
  const target = rng() * totalWeight;
  let firstIdx = 0;
  let cumulative = 0;
  for (let i = 0; i < n; i += 1) {
    cumulative += entries[i].weight;
    if (cumulative >= target) {
      firstIdx = i;
      break;
    }
  }
  chosenIndices.add(firstIdx);
  centroids.push(entries[firstIdx].normVec);

  const minDistances = new Array(n);
  for (let i = 0; i < n; i += 1) {
    minDistances[i] = similarityDistance(entries[i].normVec, centroids[0], simFn);
  }

  // 2. Choose remaining k - 1 centroids proportional to weight * D(x)^2.
  for (let c = 1; c < k; c += 1) {
    let sumProb = 0;
    const probs = new Array(n);
    for (let i = 0; i < n; i += 1) {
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
      break;
    }

    const r = rng() * sumProb;
    let acc = 0;
    let nextIdx = -1;
    for (let i = 0; i < n; i += 1) {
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
      let bestP = -1;
      for (let i = 0; i < n; i += 1) {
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

    for (let i = 0; i < n; i += 1) {
      const d = similarityDistance(entries[i].normVec, newCentroid, simFn);
      if (d < minDistances[i]) {
        minDistances[i] = d;
      }
    }
  }

  return centroids;
}

/**
 * Recompute an L2-normalized centroid and coherence stats from entry indices.
 * @param {Array<Object>} entries
 * @param {Array<number>} memberIndices
 * @param {function} simFn
 * @returns {{ centroidVec: Object<string, number>, totalWeight: number, coherence: number, minMemberSim: number }}
 */
function computeClusterMetrics(entries, memberIndices, simFn) {
  if (!memberIndices || memberIndices.length === 0) {
    return { centroidVec: {}, totalWeight: 0, coherence: 0, minMemberSim: 0 };
  }
  const vecs = new Array(memberIndices.length);
  const weights = new Array(memberIndices.length);
  let totalWeight = 0;
  for (let i = 0; i < memberIndices.length; i += 1) {
    const e = entries[memberIndices[i]];
    vecs[i] = e.normVec;
    weights[i] = e.weight;
    totalWeight += e.weight;
  }
  const centroidVec = centroid(vecs, weights);
  if (norm(centroidVec) <= 0) {
    return { centroidVec: {}, totalWeight: 0, coherence: 0, minMemberSim: 0 };
  }

  let weightedSimSum = 0;
  let minSim = Infinity;
  for (let i = 0; i < memberIndices.length; i += 1) {
    const e = entries[memberIndices[i]];
    const sim = Math.max(0, simFn(e.normVec, centroidVec));
    weightedSimSum += sim * e.weight;
    if (sim < minSim) {
      minSim = sim;
    }
  }

  return {
    centroidVec,
    totalWeight,
    coherence: totalWeight > 0 ? weightedSimSum / totalWeight : 0,
    minMemberSim: Number.isFinite(minSim) ? minSim : 0,
  };
}

/**
 * Run one deterministic pass of Outlier-Rejecting Spherical K-Means.
 * Items whose best similarity to all centroids is < minAssignSimilarity are
 * marked as outliers (-1) and never corrupt centroids.
 *
 * @param {Array<Object>} entries
 * @param {number} k
 * @param {number} maxIterations
 * @param {number} tolerance
 * @param {number} seed
 * @param {number} minAssignSimilarity
 * @param {function} simFn
 * @returns {{ centroids: Array<Object<string, number>>, assignArr: Array<number>, inertia: number, iterations: number }}
 */
function runSingleKMeans(
  entries,
  k,
  maxIterations,
  tolerance,
  seed,
  minAssignSimilarity,
  simFn
) {
  const rng = createRng(seed);
  let centroids = initKMeansPlusPlus(entries, k, rng, simFn);
  const effectiveK = centroids.length;
  const n = entries.length;

  let assignArr = new Array(n).fill(-1);
  let iterations = 0;

  for (let iter = 0; iter < maxIterations; iter += 1) {
    iterations = iter + 1;
    let changed = false;

    const clusterMembers = new Array(effectiveK);
    for (let c = 0; c < effectiveK; c += 1) {
      clusterMembers[c] = [];
    }

    // Assignment step: assign to best centroid ONLY if sim >= minAssignSimilarity.
    const nextAssign = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const vec = entries[i].normVec;
      let bestCluster = -1;
      let bestSim = 0;
      for (let c = 0; c < effectiveK; c += 1) {
        if (norm(centroids[c]) <= 0) {
          continue;
        }
        const sim = simFn(vec, centroids[c]);
        if (sim > bestSim) {
          bestSim = sim;
          bestCluster = c;
        }
      }
      if (bestCluster !== -1 && bestSim >= minAssignSimilarity && bestSim > 0) {
        nextAssign[i] = bestCluster;
        clusterMembers[bestCluster].push(i);
      } else {
        nextAssign[i] = -1;
      }
      if (nextAssign[i] !== assignArr[i]) {
        changed = true;
      }
    }

    assignArr = nextAssign;

    // Update step: recompute L2-normalized centroids strictly from inliers.
    const newCentroids = new Array(effectiveK);
    let maxShift = 0;
    for (let c = 0; c < effectiveK; c += 1) {
      const members = clusterMembers[c];
      if (members.length === 0) {
        newCentroids[c] = {};
        continue;
      }
      const metrics = computeClusterMetrics(entries, members, simFn);
      newCentroids[c] = norm(metrics.centroidVec) > 0 ? metrics.centroidVec : centroids[c];
      const shift = similarityDistance(centroids[c], newCentroids[c], simFn);
      if (shift > maxShift) {
        maxShift = shift;
      }
    }

    centroids = newCentroids;

    if (!changed || maxShift < tolerance) {
      break;
    }
  }

  // Final strict inlier verification pass
  let inertia = 0;
  for (let i = 0; i < n; i += 1) {
    const c = assignArr[i];
    if (c < 0 || c >= centroids.length || norm(centroids[c]) <= 0) {
      assignArr[i] = -1;
      inertia += entries[i].weight * 1.0;
      continue;
    }
    const sim = simFn(entries[i].normVec, centroids[c]);
    if (sim < minAssignSimilarity || sim <= 0) {
      assignArr[i] = -1;
      inertia += entries[i].weight * 1.0;
    } else {
      inertia += entries[i].weight * Math.max(0, 1 - sim);
    }
  }

  return {
    centroids,
    assignArr,
    inertia: Number.isFinite(inertia) ? inertia : 0,
    iterations,
  };
}

/**
 * Adaptive, outlier-rejecting Spherical K-Means clustering on weighted
 * L2-normalized sparse vectors.
 *
 * - Excludes zero-norm and zero-genre vectors into `outliers` (`assignments[id] = -1`)
 *   instead of dumping them into Cluster 0.
 * - Rejects outliers below `minAssignSimilarity` so incompatible genres never
 *   pollute cluster centroids.
 * - In adaptive mode (default), over-clusters internally, merges redundant
 *   clusters (`>= mergeThreshold`), prunes incoherent clusters (`< minCoherence`),
 *   and returns the top `k` coherent clusters.
 *
 * @param {Array<{ id: string, vector: Object<string, number>, weight?: number }>} items
 * @param {number} k - Maximum number of clusters to surface
 * @param {Object} [options]
 * @param {number} [options.maxIterations=50]
 * @param {number} [options.tolerance=1e-4]
 * @param {number} [options.seed=42]
 * @param {number} [options.restarts=5] - Deterministic k-means++ restarts
 * @param {boolean} [options.compressWeights=true] - Compress weights via Math.log1p(w)
 * @param {number} [options.minAssignSimilarity=0.30] - Outlier rejection threshold
 * @param {boolean} [options.adaptive=true] - Enable over-cluster -> merge -> prune -> top-k
 * @param {number} [options.mergeThreshold=0.72] - Centroid similarity above which clusters merge
 * @param {number} [options.minCoherence=0.35] - Minimum weighted mean member similarity
 * @param {boolean} [options.useGenreSimilarity=true] - Use genreSimilarity over genre/macro blocks
 * @returns {{
 *   clusters: Array<{ index: number, items: Array<Object>, itemIds: Array<string>, inlierIds: Array<string>, centroid: Object<string, number>, totalWeight: number, size: number, coherence: number, minMemberSim: number }>,
 *   outliers: Array<string>,
 *   centroids: Array<Object<string, number>>,
 *   assignments: Object<string, number>,
 *   inertia: number,
 *   iterations: number
 * }}
 */
function sphericalKMeans(items, k, options) {
  const empty = {
    clusters: [],
    outliers: [],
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
  const adaptive = opts.adaptive !== false;
  const defaultRestarts = adaptive ? 5 : 1;
  const restarts =
    Number.isFinite(opts.restarts) && opts.restarts >= 1
      ? Math.min(20, Math.floor(opts.restarts))
      : defaultRestarts;
  const compressWeights = opts.compressWeights !== false;
  const minAssignSimilarity =
    Number.isFinite(opts.minAssignSimilarity) && opts.minAssignSimilarity >= 0
      ? opts.minAssignSimilarity
      : DEFAULT_MIN_ASSIGN_SIM;
  const mergeThreshold =
    Number.isFinite(opts.mergeThreshold) && opts.mergeThreshold > 0 && opts.mergeThreshold <= 1
      ? opts.mergeThreshold
      : DEFAULT_MERGE_THRESHOLD;
  const minCoherence =
    Number.isFinite(opts.minCoherence) && opts.minCoherence >= 0 && opts.minCoherence <= 1
      ? opts.minCoherence
      : DEFAULT_MIN_COHERENCE;
  const simFn = opts.useGenreSimilarity === false ? cosineSimilarity : genreSimilarity;

  const validEntries = [];
  const excludedIds = [];
  const assignments = {};

  for (let i = 0; i < items.length; i += 1) {
    const item = items[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const id = item.id !== undefined && item.id !== null ? String(item.id) : String(i);
    const rawWeight =
      Number.isFinite(item.weight) && item.weight > 0 ? item.weight : 1;
    const weight = compressWeights ? Math.log1p(rawWeight) : rawWeight;
    const normVec = l2Normalize(item.vector);
    if (norm(normVec) > 0 && hasGenreFeatures(normVec)) {
      validEntries.push({ item, id, normVec, weight, rawWeight });
    } else {
      excludedIds.push(id);
      if (!UNSAFE_KEYS.has(id)) {
        assignments[id] = -1;
      }
    }
  }

  if (validEntries.length === 0) {
    return {
      clusters: [],
      outliers: excludedIds,
      centroids: [],
      assignments,
      inertia: 0,
      iterations: 0,
    };
  }

  // Over-cluster internally when adaptive so distinct genres never pigeonhole-merge.
  const kRaw = adaptive
    ? Math.min(validEntries.length, Math.max(requestedK * 2, requestedK + 3), 12)
    : Math.min(requestedK, validEntries.length);

  let bestRun = null;
  for (let r = 0; r < restarts; r += 1) {
    const runSeed = seed + r * 9973;
    const result = runSingleKMeans(
      validEntries,
      kRaw,
      maxIterations,
      tolerance,
      runSeed,
      minAssignSimilarity,
      simFn
    );
    if (bestRun === null || result.inertia < bestRun.inertia) {
      bestRun = result;
    }
  }

  // Collect initial non-empty clusters from bestRun.
  const rawBuckets = [];
  for (let c = 0; c < bestRun.centroids.length; c += 1) {
    rawBuckets.push({
      memberIndices: [],
      centroid: bestRun.centroids[c],
    });
  }

  const outlierEntryIndices = new Set();
  for (let i = 0; i < validEntries.length; i += 1) {
    const c = bestRun.assignArr[i];
    if (c >= 0 && c < rawBuckets.length) {
      rawBuckets[c].memberIndices.push(i);
    } else {
      outlierEntryIndices.add(i);
    }
  }

  let workingClusters = [];
  for (let c = 0; c < rawBuckets.length; c += 1) {
    if (rawBuckets[c].memberIndices.length === 0) {
      continue;
    }
    const m = computeClusterMetrics(validEntries, rawBuckets[c].memberIndices, simFn);
    if (norm(m.centroidVec) > 0) {
      workingClusters.push({
        memberIndices: rawBuckets[c].memberIndices.slice(),
        centroid: m.centroidVec,
        totalWeight: m.totalWeight,
        coherence: m.coherence,
        minMemberSim: m.minMemberSim,
      });
    } else {
      for (let j = 0; j < rawBuckets[c].memberIndices.length; j += 1) {
        outlierEntryIndices.add(rawBuckets[c].memberIndices[j]);
      }
    }
  }

  // Adaptive merge of redundant same-genre sub-clusters:
  // requires centroid similarity >= mergeThreshold (default 0.50) AND verifies
  // the merged cluster stays tight (coherence >= max(minCoherence, 0.50) and
  // minMemberSim >= minAssignSimilarity) so distinct genres can never merge.
  if (adaptive && workingClusters.length > 1) {
    const mergeCoherenceFloor = Math.max(minCoherence, 0.5);
    while (workingClusters.length > 1) {
      let bestA = -1;
      let bestB = -1;
      let bestPairSim = -1;
      let bestMerged = null;
      let bestMembers = null;

      for (let a = 0; a < workingClusters.length; a += 1) {
        for (let b = a + 1; b < workingClusters.length; b += 1) {
          const sim = simFn(workingClusters[a].centroid, workingClusters[b].centroid);
          if (sim < mergeThreshold || sim <= bestPairSim) {
            continue;
          }
          const candidateMembers = workingClusters[a].memberIndices.concat(
            workingClusters[b].memberIndices
          );
          const candidateMetrics = computeClusterMetrics(validEntries, candidateMembers, simFn);
          if (
            candidateMetrics.coherence >= mergeCoherenceFloor &&
            candidateMetrics.minMemberSim >= minAssignSimilarity
          ) {
            bestPairSim = sim;
            bestA = a;
            bestB = b;
            bestMerged = candidateMetrics;
            bestMembers = candidateMembers;
          }
        }
      }

      if (bestA === -1 || !bestMerged) {
        break;
      }

      workingClusters[bestA] = {
        memberIndices: bestMembers,
        centroid: bestMerged.centroidVec,
        totalWeight: bestMerged.totalWeight,
        coherence: bestMerged.coherence,
        minMemberSim: bestMerged.minMemberSim,
      };
      workingClusters.splice(bestB, 1);
    }
  }

  // Post-merge inlier verification & coherence pruning.
  const coherentClusters = [];
  for (let c = 0; c < workingClusters.length; c += 1) {
    const cl = workingClusters[c];
    const kept = [];
    for (let j = 0; j < cl.memberIndices.length; j += 1) {
      const idx = cl.memberIndices[j];
      const sim = simFn(validEntries[idx].normVec, cl.centroid);
      if (sim >= minAssignSimilarity && sim > 0) {
        kept.push(idx);
      } else {
        outlierEntryIndices.add(idx);
      }
    }
    if (kept.length === 0) {
      continue;
    }
    const m = computeClusterMetrics(validEntries, kept, simFn);
    if (m.coherence < minCoherence) {
      for (let j = 0; j < kept.length; j += 1) {
        outlierEntryIndices.add(kept[j]);
      }
      continue;
    }

    let minId = null;
    for (let j = 0; j < kept.length; j += 1) {
      const id = validEntries[kept[j]].id;
      if (minId === null || id < minId) {
        minId = id;
      }
    }

    coherentClusters.push({
      memberIndices: kept,
      centroid: m.centroidVec,
      totalWeight: m.totalWeight,
      coherence: m.coherence,
      minMemberSim: m.minMemberSim,
      qualityScore: m.totalWeight * (0.5 + 0.5 * m.coherence),
      minId: minId || '',
    });
  }

  // Select top requestedK coherent taste pillars; demote remaining to outliers.
  coherentClusters.sort((a, b) => {
    if (b.qualityScore !== a.qualityScore) {
      return b.qualityScore - a.qualityScore;
    }
    if (b.totalWeight !== a.totalWeight) {
      return b.totalWeight - a.totalWeight;
    }
    return a.minId < b.minId ? -1 : a.minId > b.minId ? 1 : 0;
  });

  const selectedClusters = coherentClusters.slice(0, requestedK);
  for (let c = requestedK; c < coherentClusters.length; c += 1) {
    const dropped = coherentClusters[c].memberIndices;
    for (let j = 0; j < dropped.length; j += 1) {
      outlierEntryIndices.add(dropped[j]);
    }
  }

  // Re-attach any valid unassigned entry (e.g. from a split sub-cluster dropped by top-k)
  // that genuinely belongs to one of the selected clusters (>= minAssignSimilarity)
  // while verifying the cluster remains pure (minMemberSim >= minAssignSimilarity, coherence >= minCoherence).
  if (selectedClusters.length > 0 && outlierEntryIndices.size > 0) {
    const candidatesToReattach = Array.from(outlierEntryIndices);
    for (let i = 0; i < candidatesToReattach.length; i += 1) {
      const entryIdx = candidatesToReattach[i];
      const vec = validEntries[entryIdx].normVec;
      let bestC = -1;
      let bestSim = 0;
      for (let c = 0; c < selectedClusters.length; c += 1) {
        const sim = simFn(vec, selectedClusters[c].centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestC = c;
        }
      }
      if (bestC !== -1 && bestSim >= minAssignSimilarity) {
        const nextMembers = selectedClusters[bestC].memberIndices.concat([entryIdx]);
        const nextMetrics = computeClusterMetrics(validEntries, nextMembers, simFn);
        if (
          nextMetrics.coherence >= minCoherence &&
          nextMetrics.minMemberSim >= minAssignSimilarity
        ) {
          selectedClusters[bestC].memberIndices = nextMembers;
          selectedClusters[bestC].centroid = nextMetrics.centroidVec;
          selectedClusters[bestC].totalWeight = nextMetrics.totalWeight;
          selectedClusters[bestC].coherence = nextMetrics.coherence;
          selectedClusters[bestC].minMemberSim = nextMetrics.minMemberSim;
          const entryId = validEntries[entryIdx].id;
          if (!selectedClusters[bestC].minId || entryId < selectedClusters[bestC].minId) {
            selectedClusters[bestC].minId = entryId;
          }
          outlierEntryIndices.delete(entryIdx);
        }
      }
    }
  }

  // Deterministic final ordering: largest totalWeight first, tie-break by smallest member id.
  selectedClusters.sort((a, b) => {
    if (b.totalWeight !== a.totalWeight) {
      return b.totalWeight - a.totalWeight;
    }
    return a.minId < b.minId ? -1 : a.minId > b.minId ? 1 : 0;
  });

  const clusters = [];
  const centroids = [];

  for (let idx = 0; idx < selectedClusters.length; idx += 1) {
    const cl = selectedClusters[idx];
    const cItems = [];
    const cIds = [];
    for (let j = 0; j < cl.memberIndices.length; j += 1) {
      const e = validEntries[cl.memberIndices[j]];
      cItems.push(e.item);
      cIds.push(e.id);
      if (!UNSAFE_KEYS.has(e.id)) {
        assignments[e.id] = idx;
      }
    }
    clusters.push({
      index: idx,
      items: cItems,
      itemIds: cIds,
      inlierIds: cIds.slice(),
      centroid: cl.centroid,
      totalWeight: cl.totalWeight,
      size: cItems.length,
      coherence: cl.coherence,
      minMemberSim: cl.minMemberSim,
    });
    centroids.push(cl.centroid);
  }

  const outliers = excludedIds.slice();
  outlierEntryIndices.forEach((entryIdx) => {
    const id = validEntries[entryIdx].id;
    outliers.push(id);
    if (!UNSAFE_KEYS.has(id)) {
      assignments[id] = -1;
    }
  });

  return {
    clusters,
    outliers,
    centroids,
    assignments,
    inertia: bestRun.inertia,
    iterations: bestRun.iterations,
  };
}

/**
 * Format a normalized tag string into a clean human-readable title label.
 * Delegates to `taxonomy.formatDisplayTag`.
 * @param {string} rawTag
 * @returns {string}
 */
function formatTagLabel(rawTag) {
  return taxonomy.formatDisplayTag(rawTag);
}

/**
 * Format a decade token like "decade:1990s" or "era:1990s" into a concise prefix ("90s", "2000s").
 * @param {string} decadeToken
 * @returns {string|null}
 */
function formatDecadePrefix(decadeToken) {
  if (typeof decadeToken !== 'string') {
    return null;
  }
  const match = decadeToken.match(/^(?:decade|era):(\d{4})s$/);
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
 * Parse a decade/era token into a midpoint release year (e.g. "decade:1990s" -> 1995).
 * @param {string} token
 * @returns {{ decadeKey: string, approxYear: number }|null}
 */
function parseEraToken(token) {
  if (typeof token !== 'string') {
    return null;
  }
  const lower = token.trim().toLowerCase();
  const decMatch = lower.match(/^(?:decade|era):(\d{4})s$/);
  if (decMatch) {
    const start = parseInt(decMatch[1], 10);
    if (start >= 1920 && start <= 2030) {
      return { decadeKey: 'decade:' + start + 's', approxYear: start + 5 };
    }
  }
  const yrMatch = lower.match(/^year:(\d{4})$/);
  if (yrMatch) {
    const yr = parseInt(yrMatch[1], 10);
    if (yr >= 1920 && yr <= 2030) {
      const start = Math.floor(yr / 10) * 10;
      return { decadeKey: 'decade:' + start + 's', approxYear: yr };
    }
  }
  return null;
}

/**
 * Compute weighted quantile (0..1) from sorted `{ year, weight }` observations.
 * @param {Array<{ year: number, weight: number }>} sortedObs
 * @param {number} q
 * @returns {number}
 */
function weightedQuantile(sortedObs, q) {
  let totalW = 0;
  for (let i = 0; i < sortedObs.length; i += 1) {
    totalW += sortedObs[i].weight;
  }
  if (totalW <= 0) {
    return NaN;
  }
  const target = q * totalW;
  let acc = 0;
  for (let i = 0; i < sortedObs.length; i += 1) {
    acc += sortedObs[i].weight;
    if (acc >= target) {
      return sortedObs[i].year;
    }
  }
  return sortedObs[sortedObs.length - 1].year;
}

/**
 * Evaluate strict era qualification for a cluster or track list:
 *   - Weighted year coverage >= 0.60 of totalWeight
 *   - Single-decade weighted share >= 0.70 of year-bearing weight
 *   - Weighted IQR <= 10 years
 *   - Weighted median year inside that decade
 *
 * Returns `{ decadeKey, decadeStart, prefix }` or `null`.
 * @param {Array<{ year: number, weight: number }>} yearObs
 * @param {number} totalWeight
 * @returns {{ decadeKey: string, decadeStart: number, prefix: string }|null}
 */
function evaluateStrictEra(yearObs, totalWeight) {
  if (!Array.isArray(yearObs) || yearObs.length === 0 || totalWeight <= 0) {
    return null;
  }

  let weightWithYear = 0;
  const decadeWeights = Object.create(null);

  for (let i = 0; i < yearObs.length; i += 1) {
    const { year, weight } = yearObs[i];
    if (!Number.isFinite(year) || year < 1920 || year > 2030 || !Number.isFinite(weight) || weight <= 0) {
      continue;
    }
    weightWithYear += weight;
    const decStart = Math.floor(year / 10) * 10;
    const decKey = 'decade:' + decStart + 's';
    decadeWeights[decKey] = (decadeWeights[decKey] || 0) + weight;
  }

  if (weightWithYear <= 0) {
    return null;
  }

  // 1. Coverage >= 60% of TOTAL cluster weight
  const coverage = weightWithYear / totalWeight;
  if (coverage < 0.6) {
    return null;
  }

  // 2. Find dominant decade and require >= 70% share
  const dKeys = Object.keys(decadeWeights);
  let bestKey = null;
  let bestW = 0;
  for (let i = 0; i < dKeys.length; i += 1) {
    const dk = dKeys[i];
    const w = decadeWeights[dk];
    if (w > bestW || (w === bestW && bestKey && dk < bestKey)) {
      bestW = w;
      bestKey = dk;
    }
  }
  if (!bestKey || bestW / weightWithYear < 0.7) {
    return null;
  }

  const decadeStart = parseInt(bestKey.slice(7, 11), 10);

  // 3. Weighted IQR <= 10 years and weighted median inside decade
  const sorted = yearObs
    .filter((o) => Number.isFinite(o.year) && o.year >= 1920 && o.year <= 2030 && o.weight > 0)
    .sort((a, b) => a.year - b.year);
  const q25 = weightedQuantile(sorted, 0.25);
  const median = weightedQuantile(sorted, 0.5);
  const q75 = weightedQuantile(sorted, 0.75);
  const iqr = q75 - q25;

  if (!Number.isFinite(iqr) || iqr > 10) {
    return null;
  }
  if (!Number.isFinite(median) || median < decadeStart || median > decadeStart + 9) {
    return null;
  }

  const prefix = formatDecadePrefix(bestKey);
  if (!prefix) {
    return null;
  }

  return { decadeKey: bestKey, decadeStart, prefix };
}

/**
 * Parse entity tags + optional era tokens from Map, Object, or Array format.
 * @param {Map|Object|Array|null|undefined} raw
 * @returns {{ tagWeights: Object<string, number>, years: Array<number> }}
 */
function parseEntityTagData(raw) {
  const tagWeights = {};
  const years = [];
  if (!raw) {
    return { tagWeights, years };
  }

  function processEntry(rawKey, rawWeight, extraObj) {
    if (typeof rawKey !== 'string' || !rawKey.trim()) {
      return;
    }
    const era = parseEraToken(rawKey);
    if (era) {
      years.push(era.approxYear);
      return;
    }
    const canonical = taxonomy.canonicalizeTag(rawKey);
    if (!canonical || UNSAFE_KEYS.has(canonical)) {
      return;
    }
    let w = 1;
    if (Number.isFinite(rawWeight) && rawWeight > 0) {
      w = rawWeight;
    } else if (extraObj && Number.isFinite(extraObj.count) && extraObj.count > 0) {
      w = Math.log1p(extraObj.count);
    }
    // Dampen broad umbrella tags in naming unless no specific tags exist
    tagWeights[canonical] = (Object.prototype.hasOwnProperty.call(tagWeights, canonical) ? tagWeights[canonical] : 0) + w;
  }

  if (raw instanceof Map) {
    raw.forEach((v, k) => processEntry(k, Number(v), null));
  } else if (Array.isArray(raw)) {
    for (let i = 0; i < raw.length; i += 1) {
      const entry = raw[i];
      if (typeof entry === 'string') {
        processEntry(entry, 1, null);
      } else if (entry && typeof entry === 'object') {
        const key = entry.tag || entry.name || entry.token || entry.key || '';
        const w = Number.isFinite(entry.weight) && entry.weight > 0 ? entry.weight : NaN;
        processEntry(key, w, entry);
      }
    }
  } else if (typeof raw === 'object') {
    const keys = Object.keys(raw);
    for (let i = 0; i < keys.length; i += 1) {
      processEntry(keys[i], Number(raw[keys[i]]), null);
    }
  }

  return { tagWeights, years };
}

/**
 * Lookup entity tag data from Map or plain Object.
 * @param {Map|Object} entityTags
 * @param {string} id
 * @returns {{ tagWeights: Object<string, number>, years: Array<number> }}
 */
function lookupEntityTagData(entityTags, id) {
  if (!entityTags || id === undefined || id === null) {
    return { tagWeights: {}, years: [] };
  }
  const key = String(id);
  if (entityTags instanceof Map) {
    return parseEntityTagData(entityTags.get(key));
  }
  if (typeof entityTags === 'object' && Object.prototype.hasOwnProperty.call(entityTags, key)) {
    return parseEntityTagData(entityTags[key]);
  }
  return { tagWeights: {}, years: [] };
}

/**
 * Lookup explicit release year(s) for an entity from `options.entityYears`.
 * @param {Map|Object|null|undefined} entityYears
 * @param {string} id
 * @returns {Array<number>}
 */
function lookupEntityYears(entityYears, id) {
  if (!entityYears || id === undefined || id === null) {
    return [];
  }
  const key = String(id);
  let val = null;
  if (entityYears instanceof Map) {
    val = entityYears.get(key);
  } else if (typeof entityYears === 'object' && Object.prototype.hasOwnProperty.call(entityYears, key)) {
    val = entityYears[key];
  }
  if (val === null || val === undefined) {
    return [];
  }
  const out = [];
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i += 1) {
      const y = parseYear(typeof val[i] === 'object' && val[i] ? val[i].year : val[i], 1920, 2030);
      if (y !== null) {
        out.push(y);
      }
    }
  } else if (typeof val === 'object') {
    const y = parseYear(val.year || val.releaseYear, 1920, 2030);
    if (y !== null) {
      out.push(y);
    }
  } else {
    const y = parseYear(val, 1920, 2030);
    if (y !== null) {
      out.push(y);
    }
  }
  return out;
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
  const candidates = [tag, 'genre:' + tag];
  for (let i = 0; i < candidates.length; i += 1) {
    const c = candidates[i];
    let v;
    if (dfMap instanceof Map) {
      v = dfMap.get(c);
    } else if (typeof dfMap === 'object' && Object.prototype.hasOwnProperty.call(dfMap, c)) {
      v = dfMap[c];
    }
    if (Number.isFinite(v) && v > 0) {
      return v;
    }
  }
  return 0;
}

/**
 * Extract normalized member list `{ id, weight }` from a cluster entry.
 * Prefers `inlierIds` / `items` so outliers never affect naming.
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
    const ids = Array.isArray(cluster.inlierIds)
      ? cluster.inlierIds
      : Array.isArray(cluster.itemIds)
      ? cluster.itemIds
      : [];
    return ids.map((id) => ({ id: String(id), weight: 1 }));
  }
  return [];
}

/**
 * Build candidate display titles from ranked canonical tags, deduplicating
 * redundant parent/child pairs (e.g. "Rock & Alternative Rock", "Pop & K-Pop").
 * @param {Array<{ tag: string, score: number }>} scoredTags
 * @param {string|null} eraPrefix
 * @param {string} fallbackTitle
 * @returns {Array<string>}
 */
function buildCandidateTitles(scoredTags, eraPrefix, fallbackTitle) {
  const uniqueTags = [];
  const seenLabels = new Set();

  for (let i = 0; i < scoredTags.length && uniqueTags.length < 6; i += 1) {
    const tag = scoredTags[i].tag;
    const label = formatTagLabel(tag);
    if (!label) {
      continue;
    }
    const lower = label.toLowerCase();
    if (!seenLabels.has(lower)) {
      seenLabels.add(lower);
      uniqueTags.push({ tag, label });
    }
  }

  const prefix = eraPrefix ? eraPrefix + ' ' : '';
  const candidates = [];

  if (uniqueTags.length >= 2) {
    // Primary pair: pick first tag + first non-redundant complementary tag
    const primary = uniqueTags[0];
    const complements = [];
    for (let j = 1; j < uniqueTags.length; j += 1) {
      if (!taxonomy.isParentChildTagPair(primary.tag, uniqueTags[j].tag)) {
        complements.push(uniqueTags[j]);
      }
    }
    for (let c = 0; c < Math.min(complements.length, 3); c += 1) {
      candidates.push(prefix + primary.label + ' & ' + complements[c].label);
    }
    if (complements.length >= 2) {
      candidates.push(prefix + complements[0].label + ' & ' + complements[1].label);
    }
    if (prefix && complements.length > 0) {
      candidates.push(primary.label + ' & ' + complements[0].label);
    }
    candidates.push(prefix + primary.label);
    candidates.push(prefix + primary.label + ' Mix');
  } else if (uniqueTags.length === 1) {
    candidates.push(prefix + uniqueTags[0].label);
    candidates.push(prefix + uniqueTags[0].label + ' Mix');
  } else if (eraPrefix) {
    candidates.push(eraPrefix + ' Mix');
  } else {
    candidates.push(fallbackTitle || 'Taste Mix');
  }

  return candidates;
}

/**
 * Pick the first unique title from `candidateNames`, applying Roman numeral
 * suffixing if all base candidates are already taken.
 * @param {Array<string>} candidateNames
 * @param {Set<string>} usedTitles
 * @param {string} fallbackBase
 * @returns {string}
 */
function pickUniqueTitle(candidateNames, usedTitles, fallbackBase) {
  for (let j = 0; j < candidateNames.length; j += 1) {
    const cand = candidateNames[j].trim();
    const key = cand.toLowerCase();
    if (cand && !usedTitles.has(key)) {
      usedTitles.add(key);
      return cand;
    }
  }
  const base = (candidateNames[0] || fallbackBase || 'Taste Mix').trim();
  for (let suffixIdx = 1; suffixIdx < 100; suffixIdx += 1) {
    const suffix =
      suffixIdx < ROMAN_NUMERALS.length
        ? ' ' + ROMAN_NUMERALS[suffixIdx]
        : ' #' + (suffixIdx + 1);
    const attempt = base + suffix;
    const key = attempt.toLowerCase();
    if (!usedTitles.has(key)) {
      usedTitles.add(key);
      return attempt;
    }
  }
  return base;
}

/**
 * Automatically name each cluster from its most discriminative canonical tags
 * using cluster-vs-global TF-IDF, cluster exclusivity, umbrella dampening,
 * parent/child deduplication, and strict release-year era qualification.
 *
 * Strict era prefix rules:
 *   - Weighted year coverage >= 0.60 of total cluster weight
 *   - Single-decade weighted share >= 0.70
 *   - Weighted IQR <= 10 years & weighted median inside decade
 *   - Never emits "2020s" unless contrasting with an older identical-genre cluster
 *
 * @param {Array<Object|Array>} clusters
 * @param {Object<string, Array|Object|Map>|Map} entityTags
 * @param {Object<string, number>|Map} [globalTagDf]
 * @param {Object} [options]
 * @param {Object<string, number|Array<number>>|Map} [options.entityYears] - Actual release years per entity
 * @param {number} [options.totalDocs]
 * @param {number} [options.topTagCount=5]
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
  const entityYears = opts.entityYears || null;

  const extraStopwords = new Set();
  if (opts.stopwords) {
    const list = opts.stopwords instanceof Set ? Array.from(opts.stopwords) : opts.stopwords;
    if (Array.isArray(list)) {
      for (let i = 0; i < list.length; i += 1) {
        const s = taxonomy.stripLatinDiacritics(String(list[i] || '')).trim().toLowerCase();
        if (s) {
          extraStopwords.add(s);
        }
      }
    }
  }

  const clusterStats = [];
  const computedGlobalDf = {};
  let totalClusteredDocs = 0;

  for (let c = 0; c < clusters.length; c += 1) {
    const members = extractClusterMembers(clusters[c]);
    const tagWeightSum = {};
    const tagDocCount = {};
    const yearObs = [];
    let clusterTotalWeight = 0;

    for (let m = 0; m < members.length; m += 1) {
      const { id, weight } = members[m];
      clusterTotalWeight += weight;
      totalClusteredDocs += 1;

      const parsed = lookupEntityTagData(entityTags, id);
      const tKeys = Object.keys(parsed.tagWeights);

      let hasSpecific = false;
      for (let j = 0; j < tKeys.length; j += 1) {
        if (!taxonomy.isBroadUmbrellaTag(tKeys[j])) {
          hasSpecific = true;
          break;
        }
      }

      for (let j = 0; j < tKeys.length; j += 1) {
        const tag = tKeys[j];
        if (extraStopwords.has(tag)) {
          continue;
        }
        computedGlobalDf[tag] =
          (Object.prototype.hasOwnProperty.call(computedGlobalDf, tag)
            ? computedGlobalDf[tag]
            : 0) + 1;

        const damp = hasSpecific && taxonomy.isBroadUmbrellaTag(tag) ? 0.3 : 1.0;
        const w = parsed.tagWeights[tag] * damp * weight;
        tagWeightSum[tag] =
          (Object.prototype.hasOwnProperty.call(tagWeightSum, tag)
            ? tagWeightSum[tag]
            : 0) + w;
        tagDocCount[tag] =
          (Object.prototype.hasOwnProperty.call(tagDocCount, tag)
            ? tagDocCount[tag]
            : 0) + 1;
      }

      // Prefer explicit entityYears (actual release years); fall back to era/decade tokens in entityTags
      const explicitYears = lookupEntityYears(entityYears, id);
      const memberYears = explicitYears.length > 0 ? explicitYears : parsed.years;
      if (memberYears.length > 0) {
        const perYearW = weight / memberYears.length;
        for (let yIdx = 0; yIdx < memberYears.length; yIdx += 1) {
          yearObs.push({ year: memberYears[yIdx], weight: perYearW });
        }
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
      yearObs,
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

  // Score tags per cluster + evaluate strict era
  const clusterRankings = clusterStats.map((stat) => {
    const tags = Object.keys(stat.tagWeightSum);
    const scored = [];

    let hasSpecificInCluster = false;
    for (let i = 0; i < tags.length; i += 1) {
      if (!taxonomy.isBroadUmbrellaTag(tags[i])) {
        hasSpecificInCluster = true;
        break;
      }
    }

    for (let i = 0; i < tags.length; i += 1) {
      const tag = tags[i];
      const tf = stat.tagWeightSum[tag] / stat.totalWeight;
      const extDf = lookupDf(globalTagDf, tag);
      const localGlobalDf = Object.prototype.hasOwnProperty.call(computedGlobalDf, tag)
        ? computedGlobalDf[tag]
        : stat.tagDocCount[tag];
      const df = Math.max(extDf, localGlobalDf, 1);

      const idf = Math.log((totalDocs + 1) / (df + 1)) + 1;
      const exclusivity = localGlobalDf > 0 ? stat.tagDocCount[tag] / localGlobalDf : 1;
      const coverage = stat.size > 0 ? stat.tagDocCount[tag] / stat.size : 1;
      const umbrellaFactor =
        hasSpecificInCluster && taxonomy.isBroadUmbrellaTag(tag) ? 0.35 : 1.0;

      const score =
        tf *
        idf *
        (0.65 + 0.35 * exclusivity) *
        (0.5 + 0.5 * Math.sqrt(coverage)) *
        umbrellaFactor;

      if (Number.isFinite(score) && score > 0) {
        scored.push({ tag, score });
      }
    }

    scored.sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0;
    });

    const strictEra = evaluateStrictEra(stat.yearObs, stat.totalWeight);
    const primaryTag = scored.length > 0 ? scored[0].tag : '';

    return {
      index: stat.index,
      scoredTags: scored,
      primaryTag,
      strictEra,
    };
  });

  // Suppress "2020s" unless another cluster has the same primary genre from an older decade.
  const olderPrimaryGenres = new Set();
  for (let i = 0; i < clusterRankings.length; i += 1) {
    const info = clusterRankings[i];
    if (info.primaryTag && info.strictEra && info.strictEra.decadeStart < 2020) {
      olderPrimaryGenres.add(info.primaryTag);
    }
  }

  const usedTitles = new Set();
  const results = [];

  for (let i = 0; i < clusterRankings.length; i += 1) {
    const info = clusterRankings[i];
    let dominantDecade = null;
    if (info.strictEra) {
      if (
        info.strictEra.decadeStart < 2020 ||
        (info.primaryTag && olderPrimaryGenres.has(info.primaryTag))
      ) {
        dominantDecade = info.strictEra.prefix;
      }
    }

    const candidateNames = buildCandidateTitles(
      info.scoredTags,
      dominantDecade,
      'Taste Mix ' + (i + 1)
    );
    const chosen = pickUniqueTitle(candidateNames, usedTitles, 'Taste Mix ' + (i + 1));
    const topTags = info.scoredTags.slice(0, topTagCount).map((s) => s.tag);

    results.push({
      index: info.index,
      name: chosen,
      title: chosen,
      topTags,
      decade: dominantDecade,
      scoredTags: info.scoredTags.slice(0, topTagCount),
    });
  }

  return results;
}

/**
 * Derive or verify a mix title directly from its final selected tracks,
 * guaranteeing that the displayed genre labels and era prefix honestly reflect
 * the tracks actually inside the mix.
 *
 * @param {Array<Object>} tracks - Final selected tracks (may carry `tags`, `genres`, `vector`, `releaseYear`/`release_date`/`year`)
 * @param {string} [fallbackTitle='Taste Mix']
 * @param {Set<string>|Array<string>|null} [usedTitles] - Titles already used by other mixes
 * @param {Object} [options]
 * @param {Object|Map} [options.entityTags] - Optional artistKey -> tags fallback map
 * @param {boolean} [options.allowCurrentDecade=false] - Allow "2020s" prefix (e.g. contrasting with older cluster)
 * @param {number} [options.topTagCount=4]
 * @returns {{ name: string, title: string, topTags: Array<string>, decade: string|null }}
 */
function nameMixFromTracks(tracks, fallbackTitle, usedTitles, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const topTagCount =
    Number.isFinite(opts.topTagCount) && opts.topTagCount >= 1
      ? Math.floor(opts.topTagCount)
      : 4;
  const fallback =
    typeof fallbackTitle === 'string' && fallbackTitle.trim()
      ? fallbackTitle.trim()
      : 'Taste Mix';

  let usedSet;
  if (usedTitles instanceof Set) {
    usedSet = usedTitles;
  } else if (Array.isArray(usedTitles)) {
    usedSet = new Set(usedTitles.map((t) => String(t || '').trim().toLowerCase()).filter(Boolean));
  } else {
    usedSet = new Set();
  }

  if (!Array.isArray(tracks) || tracks.length === 0) {
    const chosen = pickUniqueTitle([fallback], usedSet, fallback);
    return { name: chosen, title: chosen, topTags: [], decade: null };
  }

  const tagWeightSum = {};
  const tagDocCount = {};
  const yearObs = [];
  let totalWeight = 0;

  for (let i = 0; i < tracks.length; i += 1) {
    const trk = tracks[i];
    if (!trk || typeof trk !== 'object') {
      continue;
    }
    const w = Number.isFinite(trk.score) && trk.score > 0 ? 0.5 + trk.score : 1;
    totalWeight += w;

    // Extract canonical tags from track metadata, vector `genre:*` keys, or entityTags fallback
    const trkTags = {};
    const collectTag = (rawTag, tw) => {
      const canonical = taxonomy.canonicalizeTag(rawTag);
      if (!canonical || UNSAFE_KEYS.has(canonical)) {
        return;
      }
      const weightVal = Number.isFinite(tw) && tw > 0 ? tw : 1;
      trkTags[canonical] = (trkTags[canonical] || 0) + weightVal;
    };

    if (Array.isArray(trk.genres)) {
      for (let j = 0; j < trk.genres.length; j += 1) {
        const g = trk.genres[j];
        collectTag(typeof g === 'string' ? g : g && g.name, typeof g === 'object' && g ? g.weight || 1.2 : 1.2);
      }
    }
    if (Array.isArray(trk.tags)) {
      for (let j = 0; j < trk.tags.length; j += 1) {
        const t = trk.tags[j];
        collectTag(typeof t === 'string' ? t : t && (t.name || t.tag), typeof t === 'object' && t ? t.weight || 1 : 1);
      }
    }
    if (Object.keys(trkTags).length === 0 && trk.vector && typeof trk.vector === 'object') {
      const vKeys = Object.keys(trk.vector);
      for (let j = 0; j < vKeys.length; j += 1) {
        const vk = vKeys[j];
        if (vk.indexOf('genre:') === 0 && Number.isFinite(trk.vector[vk]) && trk.vector[vk] > 0) {
          collectTag(vk.slice(6), trk.vector[vk]);
        }
      }
    }
    if (Object.keys(trkTags).length === 0 && opts.entityTags && trk.artistKey) {
      const fallbackData = lookupEntityTagData(opts.entityTags, trk.artistKey);
      const fk = Object.keys(fallbackData.tagWeights);
      for (let j = 0; j < fk.length; j += 1) {
        trkTags[fk[j]] = fallbackData.tagWeights[fk[j]];
      }
    }

    const tkKeys = Object.keys(trkTags);
    let hasSpecific = false;
    for (let j = 0; j < tkKeys.length; j += 1) {
      if (!taxonomy.isBroadUmbrellaTag(tkKeys[j])) {
        hasSpecific = true;
        break;
      }
    }
    for (let j = 0; j < tkKeys.length; j += 1) {
      const tag = tkKeys[j];
      const damp = hasSpecific && taxonomy.isBroadUmbrellaTag(tag) ? 0.3 : 1.0;
      tagWeightSum[tag] = (tagWeightSum[tag] || 0) + trkTags[tag] * damp * w;
      tagDocCount[tag] = (tagDocCount[tag] || 0) + 1;
    }

    // Extract actual track/album release year (never artist birth year)
    const rawYear =
      trk.releaseYear !== undefined && trk.releaseYear !== null
        ? trk.releaseYear
        : trk.release_date || trk.releaseDate || trk.year || null;
    const yr = parseYear(rawYear, 1920, 2030);
    if (yr !== null) {
      yearObs.push({ year: yr, weight: w });
    }
  }

  const tags = Object.keys(tagWeightSum);
  if (tags.length === 0) {
    const chosen = pickUniqueTitle([fallback], usedSet, fallback);
    return { name: chosen, title: chosen, topTags: [], decade: null };
  }

  let hasSpecific = false;
  for (let i = 0; i < tags.length; i += 1) {
    if (!taxonomy.isBroadUmbrellaTag(tags[i])) {
      hasSpecific = true;
      break;
    }
  }

  const scoredTags = tags
    .map((tag) => {
      const coverage = tagDocCount[tag] / Math.max(1, tracks.length);
      const damp = hasSpecific && taxonomy.isBroadUmbrellaTag(tag) ? 0.35 : 1.0;
      const score = (tagWeightSum[tag] / Math.max(1e-9, totalWeight)) * (0.4 + 0.6 * Math.sqrt(coverage)) * damp;
      return { tag, score };
    })
    .filter((s) => Number.isFinite(s.score) && s.score > 0)
    .sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0;
    });

  const strictEra = evaluateStrictEra(yearObs, totalWeight);
  let decadePrefix = null;
  if (strictEra) {
    if (strictEra.decadeStart < 2020 || opts.allowCurrentDecade === true) {
      decadePrefix = strictEra.prefix;
    }
  }

  const candidateNames = buildCandidateTitles(scoredTags, decadePrefix, fallback);
  const chosen = pickUniqueTitle(candidateNames, usedSet, fallback);
  const topTags = scoredTags.slice(0, topTagCount).map((s) => s.tag);

  return {
    name: chosen,
    title: chosen,
    topTags,
    decade: decadePrefix,
  };
}

module.exports = {
  DEFAULT_MIN_ASSIGN_SIM,
  DEFAULT_MERGE_THRESHOLD,
  DEFAULT_MIN_COHERENCE,
  sphericalKMeans,
  nameClusters,
  nameMixFromTracks,
  formatTagLabel,
  evaluateStrictEra,
  createRng,
};
