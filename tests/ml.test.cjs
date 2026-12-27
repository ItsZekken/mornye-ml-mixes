'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');

const taxonomy = require('../src/ml/taxonomy');
const vectors = require('../src/ml/vectors');
const sessions = require('../src/ml/sessions');
const kmeans = require('../src/ml/kmeans');
const scorer = require('../src/ml/scorer');
const mmr = require('../src/ml/mmr');
const sequencer = require('../src/ml/sequencer');

const EPS = 1e-9;

function assertClose(actual, expected, tol = EPS, msg) {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    msg || `Expected ${actual} to be within ${tol} of ${expected}`
  );
}

// ============================================================================
// 1. vectors.js
// ============================================================================

test('vectors: dot, norm, l2Normalize, and cosineSimilarity exact math', () => {
  const a = { rock: 3, indie: 4 };
  const b = { indie: 2, jazz: 5 };
  const ortho = { ambient: 1, drone: 2 };

  assert.equal(vectors.dot(a, b), 8);
  assert.equal(vectors.dot(a, ortho), 0);
  assert.equal(vectors.dot(null, a), 0);
  assert.equal(vectors.dot({}, a), 0);

  assertClose(vectors.norm(a), 5);
  assert.equal(vectors.norm({}), 0);
  assert.equal(vectors.norm({ a: 0, b: NaN }), 0);

  const unitA = vectors.l2Normalize(a);
  assertClose(vectors.norm(unitA), 1, 1e-12);
  assertClose(unitA.rock, 0.6, 1e-12);
  assertClose(unitA.indie, 0.8, 1e-12);
  // Original vector must not be mutated
  assert.equal(a.rock, 3);
  assert.deepEqual(vectors.l2Normalize({}), {});
  assert.deepEqual(vectors.l2Normalize({ x: 0 }), {});

  assertClose(vectors.cosineSimilarity(a, a), 1, 1e-12);
  assertClose(vectors.cosineSimilarity(a, { rock: 30, indie: 40 }), 1, 1e-12);
  assertClose(vectors.cosineSimilarity(a, { rock: -3, indie: -4 }), -1, 1e-12);
  assert.equal(vectors.cosineSimilarity(a, ortho), 0);
  assert.equal(vectors.cosineSimilarity(a, {}), 0);
  assert.equal(vectors.cosineSimilarity({}, {}), 0);
});

test('vectors: addScaled and weighted centroid produce L2-normalized centroid', () => {
  const target = { rock: 1 };
  vectors.addScaled(target, { rock: 2, pop: 3 }, 0.5);
  assertClose(target.rock, 2);
  assertClose(target.pop, 1.5);

  // Exact cancellation removes zero entries
  vectors.addScaled(target, { rock: 2 }, -1);
  assert.equal(Object.prototype.hasOwnProperty.call(target, 'rock'), false);

  const v1 = vectors.l2Normalize({ rock: 1, indie: 0 });
  const v2 = vectors.l2Normalize({ rock: 0, indie: 1 });
  const c = vectors.centroid([v1, v2], [3, 1]);
  assertClose(vectors.norm(c), 1, 1e-12);
  assert.ok(c.rock > c.indie, 'Higher-weight vector should dominate centroid');
  assertClose(c.rock / c.indie, 3, 1e-12);
  assert.deepEqual(vectors.centroid([]), {});
});

test('vectors: buildTfIdfVectors gives rare tags strictly higher weight than common tags', () => {
  const docs = [
    { id: 'e1', tokens: ['rock', 'shoegaze'] },
    { id: 'e2', tokens: ['rock', 'post-punk'] },
    { id: 'e3', tokens: ['rock', 'dream pop'] },
    { id: 'e4', tokens: ['rock', 'noise rock'] },
  ];

  const { vectors: vecs, idf, df, docCount } = vectors.buildTfIdfVectors(docs);
  assert.equal(docCount, 4);
  assert.equal(df.rock, 4);
  assert.equal(df.shoegaze, 1);

  // Verify exact smoothed IDF: ln((N + 1) / (df + 1)) + 1
  assertClose(idf.rock, Math.log((4 + 1) / (4 + 1)) + 1, 1e-12);
  assertClose(idf.shoegaze, Math.log((4 + 1) / (1 + 1)) + 1, 1e-12);
  assert.ok(idf.shoegaze > idf.rock, 'Rare tag must have strictly higher IDF');

  // Within e1, rare tag weight must exceed common tag weight, and vector must be unit length
  assert.ok(vecs.e1.shoegaze > vecs.e1.rock);
  assertClose(vectors.norm(vecs.e1), 1, 1e-12);

  // Empty input
  assert.deepEqual(vectors.buildTfIdfVectors([]), {
    vectors: {},
    idf: {},
    df: {},
    docCount: 0,
  });
});

test('vectors: buildEntityFeatures encodes decade buckets and co-artist prefixes', () => {
  assert.equal(vectors.yearToDecade(1994), 'decade:1990s');
  assert.equal(vectors.yearToDecade('2023-11-04'), 'decade:2020s');
  assert.equal(vectors.yearToDecade(1700), null);
  assert.equal(vectors.yearToDecade(null), null);

  const feats = vectors.buildEntityFeatures({
    tags: [{ name: 'Shoegaze', count: 10 }, 'Dream Pop'],
    genres: ['Indie Rock'],
    year: '1991-11-04',
    coArtists: { 'mbid-artist-a': 2.0, 'co:mbid-artist-b': 1.0 },
  });

  assert.ok(feats.shoegaze > 0);
  assert.ok(feats['dream pop'] > 0);
  assertClose(feats['indie rock'], 1.2);
  assertClose(feats['decade:1990s'], 0.75);
  assertClose(feats['co:mbid-artist-a'], 1.0);
  assertClose(feats['co:mbid-artist-b'], 0.5);
  assert.equal(feats['co:co:mbid-artist-b'], undefined);
});

// ============================================================================
// 2. sessions.js
// ============================================================================

test('sessions: temporalDecay obeys exact exp(-lambda * dt) and is strictly monotonic', () => {
  const lambda = 0.035;
  assert.equal(sessions.temporalDecay(0, lambda), 1);
  assert.equal(sessions.temporalDecay(-5, lambda), 1);
  assert.equal(sessions.temporalDecay(NaN, lambda), 0);
  assert.equal(sessions.temporalDecay(10, 0), 1);

  const ages = [0, 1, 5, 14, 30, 90, 365];
  const weights = ages.map((d) => sessions.temporalDecay(d, lambda));
  for (let i = 0; i < ages.length; i++) {
    assertClose(weights[i], Math.exp(-lambda * ages[i]), 1e-12);
    if (i > 0) {
      assert.ok(weights[i] < weights[i - 1], `Weight at ${ages[i]}d must be < weight at ${ages[i - 1]}d`);
    }
  }
});

test('sessions: segmentSessions splits strictly at >1800s boundary without mutating input', () => {
  const base = 1700000000;
  // Pass listens intentionally out of chronological order
  const listens = [
    { trackName: 't3', artistName: 'A', listenedAt: base + 1800 + 1801 }, // new session (gap 1801)
    { trackName: 't1', artistName: 'A', listenedAt: base },
    { trackName: 't2', artistName: 'B', listenedAt: base + 1800 }, // exact 1800s -> same session
    { trackName: 't4', artistName: 'C', listenedAt: base + 1800 + 1801 + 300 }, // same as t3
  ];
  const originalFirst = listens[0].trackName;

  const segs = sessions.segmentSessions(listens, 1800);
  assert.equal(listens[0].trackName, originalFirst, 'Input listens array must not be mutated');
  assert.equal(segs.length, 2);
  assert.deepEqual(segs[0].map((l) => l.trackName), ['t1', 't2']);
  assert.deepEqual(segs[1].map((l) => l.trackName), ['t3', 't4']);

  assert.deepEqual(sessions.segmentSessions([]), []);
});

test('sessions: buildPpmiMatrix assigns positive PPMI to co-occurring artists and 0/absent to unrelated', () => {
  const sess = [
    // Cluster 1: Radiohead & Thom Yorke co-occur repeatedly
    [{ artistName: 'Radiohead' }, { artistName: 'Thom Yorke' }],
    [{ artistName: 'Radiohead' }, { artistName: 'Thom Yorke' }],
    [{ artistName: 'Radiohead' }, { artistName: 'Thom Yorke' }],
    [{ artistName: 'Radiohead' }, { artistName: 'Atoms for Peace' }],
    [{ artistName: 'Radiohead' }, { artistName: 'Atoms for Peace' }],
    // Cluster 2: Miles Davis & John Coltrane co-occur repeatedly (never with Radiohead)
    [{ artistName: 'Miles Davis' }, { artistName: 'John Coltrane' }],
    [{ artistName: 'Miles Davis' }, { artistName: 'John Coltrane' }],
    [{ artistName: 'Miles Davis' }, { artistName: 'John Coltrane' }],
    [{ artistName: 'Miles Davis' }, { artistName: 'Bill Evans' }],
    [{ artistName: 'Miles Davis' }, { artistName: 'Bill Evans' }],
  ];

  const ppmi = sessions.buildPpmiMatrix(sess, null, { minCount: 2 });
  assert.ok(ppmi['Radiohead'] && ppmi['Radiohead']['Thom Yorke'] > 0);
  assert.ok(ppmi['Miles Davis'] && ppmi['Miles Davis']['John Coltrane'] > 0);
  // Unrelated pair never co-occurred
  assert.equal((ppmi['Radiohead'] && ppmi['Radiohead']['Miles Davis']) || 0, 0);
  assert.equal((ppmi['Miles Davis'] && ppmi['Miles Davis']['Thom Yorke']) || 0, 0);
});

test('sessions: circadian 4-slot assignment and UTC offset handling (-gobackend.getLocalTime().offsetMinutes)', () => {
  // Verify 4 slots across full 24h cycle
  for (let h = 5; h <= 11; h++) assert.equal(sessions.getTimeSlot(h), 'morning');
  for (let h = 12; h <= 17; h++) assert.equal(sessions.getTimeSlot(h), 'afternoon');
  for (let h = 18; h <= 22; h++) assert.equal(sessions.getTimeSlot(h), 'evening');
  for (const h of [23, 0, 1, 2, 3, 4]) assert.equal(sessions.getTimeSlot(h), 'late_night');

  // Simulate gobackend.getLocalTime() for Colombia (UTC-5):
  // Mornye Rust clock.rs returns offsetMinutes = -(utcOffset/60) = +300 for UTC-5.
  // Passing tzOffsetMinutes = -localTime.offsetMinutes = -300 converts UTC -> local.
  const gobackendOffsetMinutes = 300; // UTC-5
  const tzOffsetMinutes = -gobackendOffsetMinutes;

  // 2026-06-15T14:00:00Z -> 09:00 local (morning)
  const tsMorningLocal = Date.UTC(2026, 5, 15, 14, 0, 0) / 1000;
  // 2026-06-15T20:00:00Z -> 15:00 local (afternoon)
  const tsAfternoonLocal = Date.UTC(2026, 5, 15, 20, 0, 0) / 1000;
  // 2026-06-16T01:00:00Z -> 20:00 local (evening)
  const tsEveningLocal = Date.UTC(2026, 5, 16, 1, 0, 0) / 1000;
  // 2026-06-16T05:00:00Z -> 00:00 local (late_night)
  const tsLateNightLocal = Date.UTC(2026, 5, 16, 5, 0, 0) / 1000;

  const entityVectors = {
    a_morning: { acoustic: 1 },
    a_afternoon: { indie: 1 },
    a_evening: { jazz: 1 },
    a_night: { ambient: 1 },
  };

  const listens = [
    { artistKey: 'a_morning', listenedAt: tsMorningLocal },
    { artistKey: 'a_afternoon', listenedAt: tsAfternoonLocal },
    { artistKey: 'a_evening', listenedAt: tsEveningLocal },
    { artistKey: 'a_night', listenedAt: tsLateNightLocal },
  ];

  const profile = sessions.buildCircadianProfile(listens, entityVectors, tzOffsetMinutes);
  assertClose(profile.morning.acoustic, 1, 1e-12);
  assertClose(profile.afternoon.indie, 1, 1e-12);
  assertClose(profile.evening.jazz, 1, 1e-12);
  assertClose(profile.late_night.ambient, 1, 1e-12);

  // Confirm UTC (offset 0) would have placed 14:00Z in afternoon instead of morning
  const utcProfile = sessions.buildCircadianProfile(listens, entityVectors, 0);
  assert.equal(utcProfile.morning.acoustic, undefined);
  assert.ok(utcProfile.afternoon.acoustic > 0);
});

test('sessions: computeAlbumAffinity boosts >=4 consecutive distinct tracks and ignores <4 or single-track repeats', () => {
  const base = 1700000000;
  const sess = [
    // Valid full-album run: 5 consecutive distinct tracks from Album A
    [
      { releaseGroupMbid: 'alb-full', recordingMbid: 't1', listenedAt: base + 0 },
      { releaseGroupMbid: 'alb-full', recordingMbid: 't2', listenedAt: base + 200 },
      { releaseGroupMbid: 'alb-full', recordingMbid: 't3', listenedAt: base + 400 },
      { releaseGroupMbid: 'alb-full', recordingMbid: 't4', listenedAt: base + 600 },
      { releaseGroupMbid: 'alb-full', recordingMbid: 't5', listenedAt: base + 800 },
    ],
    // Short run: only 3 consecutive distinct tracks from Album B (< 4)
    [
      { releaseGroupMbid: 'alb-short', recordingMbid: 's1', listenedAt: base + 5000 },
      { releaseGroupMbid: 'alb-short', recordingMbid: 's2', listenedAt: base + 5200 },
      { releaseGroupMbid: 'alb-short', recordingMbid: 's3', listenedAt: base + 5400 },
    ],
    // Single track repeated 5 times (not distinct tracks)
    [
      { releaseGroupMbid: 'alb-loop', recordingMbid: 'same', listenedAt: base + 9000 },
      { releaseGroupMbid: 'alb-loop', recordingMbid: 'same', listenedAt: base + 9200 },
      { releaseGroupMbid: 'alb-loop', recordingMbid: 'same', listenedAt: base + 9400 },
      { releaseGroupMbid: 'alb-loop', recordingMbid: 'same', listenedAt: base + 9600 },
      { releaseGroupMbid: 'alb-loop', recordingMbid: 'same', listenedAt: base + 9800 },
    ],
  ];

  const aff = sessions.computeAlbumAffinity(sess, { minRunLength: 4 });
  assert.ok(aff['alb-full'] > 0 && aff['alb-full'] <= 1, 'Full-album run should have affinity in (0, 1]');
  assert.equal(aff['alb-short'], undefined, '<4 consecutive tracks should not receive affinity');
  assert.equal(aff['alb-loop'], undefined, 'Single repeated track should not count as full-album run');
});

test('sessions: computeFatigueScores penalizes recently overplayed tracks/albums more than older or rare plays', () => {
  const now = 1700000000;
  const day = 86400;
  const listens = [
    // Overplayed today (5 listens)
    { recordingMbid: 'trk-hot', releaseGroupMbid: 'alb-hot', artistName: 'HotArtist', listenedAt: now - 600 },
    { recordingMbid: 'trk-hot', releaseGroupMbid: 'alb-hot', artistName: 'HotArtist', listenedAt: now - 1200 },
    { recordingMbid: 'trk-hot', releaseGroupMbid: 'alb-hot', artistName: 'HotArtist', listenedAt: now - 1800 },
    { recordingMbid: 'trk-hot', releaseGroupMbid: 'alb-hot', artistName: 'HotArtist', listenedAt: now - 2400 },
    { recordingMbid: 'trk-hot', releaseGroupMbid: 'alb-hot', artistName: 'HotArtist', listenedAt: now - 3000 },
    // Played once 5 days ago
    { recordingMbid: 'trk-mild', releaseGroupMbid: 'alb-mild', artistName: 'MildArtist', listenedAt: now - 5 * day },
    // Played 20 days ago (outside 7-day window)
    { recordingMbid: 'trk-old', releaseGroupMbid: 'alb-old', artistName: 'OldArtist', listenedAt: now - 20 * day },
  ];

  const fatigue = sessions.computeFatigueScores(listens, now, 7);
  assert.ok(fatigue.tracks['trk-hot'] > fatigue.tracks['trk-mild']);
  assert.ok(fatigue.tracks['trk-hot'] > 0.8 && fatigue.tracks['trk-hot'] <= 1);
  assert.ok(fatigue.albums['alb-hot'] > fatigue.albums['alb-mild']);
  assert.equal(fatigue.tracks['trk-old'], undefined, 'Listens older than windowDays should have no fatigue');
  assert.equal(fatigue.albums['alb-old'], undefined);
});

// ============================================================================
// 3. kmeans.js
// ============================================================================

test('kmeans: sphericalKMeans is deterministic, separates distinct genre clusters, and produces unit centroids', () => {
  const items = [
    // Cluster A: Shoegaze / Dream Pop
    { id: 'sg1', vector: { shoegaze: 1.0, 'dream pop': 0.8, 'decade:1990s': 0.5 }, weight: 5 },
    { id: 'sg2', vector: { shoegaze: 0.9, 'dream pop': 0.9, 'decade:1990s': 0.4 }, weight: 4 },
    { id: 'sg3', vector: { shoegaze: 0.8, 'dream pop': 1.0, 'decade:1990s': 0.5 }, weight: 3 },
    // Cluster B: Jazz / Bebop
    { id: 'jz1', vector: { jazz: 1.0, bebop: 0.8, 'decade:1960s': 0.5 }, weight: 4 },
    { id: 'jz2', vector: { jazz: 0.9, bebop: 0.9, 'decade:1960s': 0.4 }, weight: 3 },
    { id: 'jz3', vector: { jazz: 0.85, bebop: 0.75, 'decade:1960s': 0.5 }, weight: 2 },
    // Cluster C: Techno / IDM
    { id: 'tc1', vector: { techno: 1.0, idm: 0.8, 'decade:2010s': 0.5 }, weight: 2 },
    { id: 'tc2', vector: { techno: 0.9, idm: 0.9, 'decade:2010s': 0.4 }, weight: 2 },
    { id: 'tc3', vector: { techno: 0.8, idm: 1.0, 'decade:2010s': 0.5 }, weight: 1 },
  ];

  const run1 = kmeans.sphericalKMeans(items, 3, { seed: 1337, restarts: 3 });
  const run2 = kmeans.sphericalKMeans(items, 3, { seed: 1337, restarts: 3 });

  assert.deepEqual(run1.assignments, run2.assignments, 'Same seed must give identical assignments');
  assert.deepEqual(run1.centroids, run2.centroids, 'Same seed must give identical centroids');
  assert.equal(run1.inertia, run2.inertia);

  assert.equal(run1.clusters.length, 3);
  for (const c of run1.centroids) {
    assertClose(vectors.norm(c), 1, 1e-9, 'Every centroid must be L2-normalized');
  }

  // Verify exact separation of all 3 synthetic genre groups
  assert.equal(run1.assignments.sg1, run1.assignments.sg2);
  assert.equal(run1.assignments.sg2, run1.assignments.sg3);
  assert.equal(run1.assignments.jz1, run1.assignments.jz2);
  assert.equal(run1.assignments.jz2, run1.assignments.jz3);
  assert.equal(run1.assignments.tc1, run1.assignments.tc2);
  assert.equal(run1.assignments.tc2, run1.assignments.tc3);
  const distinctClusters = new Set([run1.assignments.sg1, run1.assignments.jz1, run1.assignments.tc1]);
  assert.equal(distinctClusters.size, 3, 'Each well-separated genre must occupy its own cluster');

  // Clusters must be ordered by totalWeight descending
  assert.ok(run1.clusters[0].totalWeight >= run1.clusters[1].totalWeight);
  assert.ok(run1.clusters[1].totalWeight >= run1.clusters[2].totalWeight);
});

test('kmeans: sphericalKMeans handles edge cases (k > n, 0-norm vectors, empty input)', () => {
  // Empty input
  const emptyRes = kmeans.sphericalKMeans([], 4);
  assert.deepEqual(emptyRes.clusters, []);
  assert.deepEqual(emptyRes.centroids, []);

  // k <= 0
  assert.deepEqual(kmeans.sphericalKMeans([{ id: 'a', vector: { x: 1 } }], 0).clusters, []);

  // k > n
  const smallItems = [
    { id: 'a', vector: { rock: 1 } },
    { id: 'b', vector: { jazz: 1 } },
  ];
  const knRes = kmeans.sphericalKMeans(smallItems, 5, { seed: 7 });
  assert.equal(knRes.clusters.length, 2);
  assert.notEqual(knRes.assignments.a, knRes.assignments.b);

  // Mixed 0-norm and valid vectors: 0-norm item must be excluded as outlier (-1), NEVER dumped into Cluster 0
  const mixedRes = kmeans.sphericalKMeans(
    [
      { id: 'v1', vector: { rock: 1 } },
      { id: 'v2', vector: { jazz: 1 } },
      { id: 'zero', vector: {} },
    ],
    2,
    { seed: 7 }
  );
  assert.equal(mixedRes.clusters.length, 2);
  assert.equal(mixedRes.assignments.zero, -1);
  assert.ok(mixedRes.outliers.includes('zero'));
  assert.ok(Number.isFinite(mixedRes.inertia));

  // All 0-norm vectors: produce 0 clusters and list all items as outliers
  const allZeroRes = kmeans.sphericalKMeans(
    [
      { id: 'z1', vector: {} },
      { id: 'z2', vector: { a: 0 } },
    ],
    3
  );
  assert.equal(allZeroRes.clusters.length, 0);
  assert.deepEqual(new Set(allZeroRes.outliers), new Set(['z1', 'z2']));
  assert.equal(allZeroRes.assignments.z1, -1);
  assert.equal(allZeroRes.assignments.z2, -1);
  assert.equal(allZeroRes.inertia, 0);
});

test('kmeans: nameClusters produces discriminative TF-IDF titles and guarantees uniqueness', () => {
  const clusters = [
    { index: 0, items: [{ id: 'a1', weight: 3 }, { id: 'a2', weight: 2 }] },
    { index: 1, items: [{ id: 'b1', weight: 3 }, { id: 'b2', weight: 2 }] },
  ];
  // Both clusters share generic "rock" & stopword "seen live", but have distinct subgenres & decades
  const entityTags = {
    a1: ['rock', 'seen live', 'shoegaze', 'dream pop', 'decade:1990s'],
    a2: ['rock', 'shoegaze', 'dream pop', 'decade:1990s'],
    b1: ['rock', 'seen live', 'boom bap', 'jazz rap', 'decade:1990s'],
    b2: ['rock', 'boom bap', 'jazz rap', 'decade:1980s'],
  };

  const named = kmeans.nameClusters(clusters, entityTags, { rock: 4, shoegaze: 2, 'dream pop': 2, 'boom bap': 2, 'jazz rap': 2 });
  assert.equal(named.length, 2);
  assert.ok(named[0].name.includes('Shoegaze') && named[0].name.includes('Dream Pop'));
  assert.ok(!named[0].name.includes('Seen Live'));
  assert.ok(named[1].name.includes('Boom Bap') && named[1].name.includes('Jazz Rap'));
  assert.notEqual(named[0].name.toLowerCase(), named[1].name.toLowerCase());

  // Uniqueness guarantee when two clusters have identical tags
  const dupClusters = [
    { index: 0, items: [{ id: 'x1' }] },
    { index: 1, items: [{ id: 'x2' }] },
    { index: 2, items: [{ id: 'x3' }] },
  ];
  const dupTags = {
    x1: ['indie rock', 'lo-fi'],
    x2: ['indie rock', 'lo-fi'],
    x3: ['indie rock', 'lo-fi'],
  };
  const dupNamed = kmeans.nameClusters(dupClusters, dupTags);
  const titleSet = new Set(dupNamed.map((c) => c.name.toLowerCase()));
  assert.equal(titleSet.size, 3, 'All cluster titles must be unique even with identical tags');
});

// ============================================================================
// 4. scorer.js
// ============================================================================

test('scorer: scoreCandidate verifies content-gated hybrid formula and bounded fatigue', () => {
  const weights = {
    alpha: 0.5,
    beta: 0.25,
    gamma: 0.15,
    delta: 0.2,
    eta: 0.35,
  };
  const candidate = {
    id: 'trk-1',
    artistKey: 'art-1',
    vector: vectors.l2Normalize({ rock: 3, indie: 4 }), // cos with { rock: 1 } = 0.6, with { indie: 1 } = 0.8
    cfScore: 0.7,
    cooccurrenceScore: 0.5,
    fatigue: 0.2,
  };
  const context = {
    centroid: { rock: 1 },
    circadianVector: { indie: 1 },
    useCircadian: true,
  };

  const res = scorer.scoreCandidate(candidate, context, weights);
  assertClose(res.components.content, 0.6, 1e-12);
  assertClose(res.components.cf, 0.7, 1e-12);
  assertClose(res.components.time, 0.8, 1e-12);
  assertClose(res.components.cooccurrence, 0.5, 1e-12);
  assertClose(res.components.fatigue, 0.2, 1e-12);

  const gate = Math.pow(0.6, 0.75);
  assertClose(res.components.contentGate, gate, 1e-12);
  const expectedGated =
    0.5 * 0.6 + gate * (0.25 * 0.7 + 0.15 * 0.8 + 0.2 * 0.5) - 0.35 * 0.2;
  assertClose(res.score, expectedGated, 1e-12);

  // Off-genre candidate (content === 0) gets contentGate === 0 so cf/time/cooccurrence add ZERO
  const offGenre = scorer.scoreCandidate(
    { id: 'off', vector: { jazz: 1 }, cfScore: 1.0, timeScore: 1.0, cooccurrenceScore: 1.0, fatigue: 0 },
    context,
    weights
  );
  assert.equal(offGenre.components.content, 0);
  assert.equal(offGenre.components.contentGate, 0);
  assert.equal(offGenre.score, 0);

  // Also test PPMI co-occurrence and fatigue lookup through context
  const ppmi = { 'art-1': { 'seed-a': 2.0 } };
  const fatigueScores = { tracks: { 'trk-1': 0.5 }, albums: {}, artists: {} };
  const ctxLookupRes = scorer.scoreCandidate(
    { id: 'trk-1', artistKey: 'art-1', vector: { rock: 1 }, cfScore: 0.4 },
    { centroid: { rock: 1 }, ppmiMatrix: ppmi, seedKeys: ['seed-a'], fatigueScores },
    weights
  );
  assert.ok(ctxLookupRes.components.cooccurrence > 0);
  assertClose(ctxLookupRes.components.fatigue, 0.5, 1e-12);
});

test('scorer: scoreAlbumsForWeek applies full-album affinity boost', () => {
  const vec = { shoegaze: 1 };
  const albums = [
    { id: 'alb-normal', albumKey: 'alb-normal', vector: vec, cfScore: 0.5 },
    { id: 'alb-fullrun', albumKey: 'alb-fullrun', vector: vec, cfScore: 0.5 },
  ];

  const ranked = scorer.scoreAlbumsForWeek(albums, {
    centroids: [vec],
    albumAffinity: { 'alb-fullrun': 0.9 },
  });

  assert.equal(ranked[0].id, 'alb-fullrun');
  assert.ok(ranked[0].score > ranked[1].score);
  assertClose(ranked[0].score - ranked[1].score, scorer.ALBUM_WEEK_WEIGHTS.albumAffinityWeight * 0.9, 1e-12);
});

test('scorer: scoreAlbumsDeepDiscovery excludes high-fatigue albums and prefers high novelty', () => {
  const vec = { jazz: 1 };
  const albums = [
    { id: 'alb-fatigued', albumKey: 'alb-fatigued', vector: vec, cfScore: 0.95, playCount: 0 },
    { id: 'alb-recent-flag', albumKey: 'alb-recent-flag', vector: vec, cfScore: 0.99, isRecentlyPlayed: true },
    { id: 'alb-known', albumKey: 'alb-known', vector: vec, cfScore: 0.6, playCount: 15 },
    { id: 'alb-novel', albumKey: 'alb-novel', vector: vec, cfScore: 0.6, playCount: 0 },
  ];

  const ranked = scorer.scoreAlbumsDeepDiscovery(albums, {
    centroids: [vec],
    fatigueScores: {
      tracks: {},
      albums: { 'alb-fatigued': 0.6, 'alb-known': 0.1, 'alb-novel': 0.0 },
      artists: {},
    },
    maxFatigue: 0.35,
  });

  const ids = ranked.map((a) => a.id);
  assert.equal(ids.includes('alb-fatigued'), false, 'High-fatigue album must be excluded');
  assert.equal(ids.includes('alb-recent-flag'), false, 'isRecentlyPlayed album must be excluded');
  assert.equal(ranked[0].id, 'alb-novel', 'Novel album with 0 plays must outrank heavily played album');
  assert.ok(ranked[0].components.novelty > ranked[1].components.novelty);
});

// ============================================================================
// 5. mmr.js
// ============================================================================

test('mmr: explorationWeight trades off relevance vs vector diversity', () => {
  // c1 and c2 are virtually identical high-scoring vectors; c3 is orthogonal with slightly lower score
  const candidates = [
    { id: 'c1', artist: 'A', score: 1.0, vector: { indie: 1.0, rock: 0.1 } },
    { id: 'c2', artist: 'B', score: 0.92, vector: { indie: 0.99, rock: 0.12 } },
    { id: 'c3', artist: 'C', score: 0.78, vector: { ambient: 1.0 } },
    { id: 'c4', artist: 'D', score: 0.1, vector: { metal: 1.0 } },
  ];

  const conservative = mmr.mmrRerank(candidates, { explorationWeight: 0.05, limit: 2 });
  const exploratory = mmr.mmrRerank(candidates, { explorationWeight: 0.85, limit: 2 });

  assert.equal(conservative[0].id, 'c1');
  assert.equal(conservative[1].id, 'c2', 'Low exploration should prioritize relevance over diversity');

  assert.equal(exploratory[0].id, 'c1');
  assert.equal(exploratory[1].id, 'c3', 'High exploration should pick diverse orthogonal vector over redundant c2');
});

test('mmr: enforces strict maxPerArtist cap, limit, and id/album deduplication', () => {
  const candidates = [
    { id: 't1', artist: 'SameArtist', album: 'Alb1', score: 1.0, vector: { a: 1 } },
    { id: 't2', artist: 'SameArtist', album: 'Alb1', score: 0.95, vector: { b: 1 } },
    { id: 't3', artist: 'SameArtist', album: 'Alb2', score: 0.9, vector: { c: 1 } },
    { id: 't4', artist: 'SameArtist', album: 'Alb3', score: 0.85, vector: { d: 1 } },
    { id: 't1', artist: 'SameArtist', album: 'Alb1', score: 0.99, vector: { a: 1 } }, // duplicate ID
    { id: 't5', artist: 'OtherArtist', album: 'Alb4', score: 0.6, vector: { e: 1 } },
    { id: 't6', artist: 'ThirdArtist', album: 'Alb5', score: 0.5, vector: { f: 1 } },
  ];

  const out = mmr.mmrRerank(candidates, { maxPerArtist: 2, limit: 4, explorationWeight: 0.3 });
  assert.equal(out.length, 4);

  const sameArtistCount = out.filter((t) => t.artist === 'SameArtist').length;
  assert.ok(sameArtistCount <= 2, `Expected <= 2 tracks for SameArtist, got ${sameArtistCount}`);

  const uniqueIds = new Set(out.map((t) => t.id));
  assert.equal(uniqueIds.size, out.length, 'Duplicate IDs must be excluded');

  // Album deduplication
  const dedupedAlbums = mmr.mmrRerank(candidates, { maxPerArtist: 5, dedupeAlbum: true, limit: 5 });
  const albumSet = new Set(dedupedAlbums.map((t) => t.album));
  assert.equal(albumSet.size, dedupedAlbums.length);
});

// ============================================================================
// 6. sequencer.js
// ============================================================================

test('sequencer: improves cosine transition smoothness vs alternating dissimilar tracks and avoids back-to-back same artist', () => {
  // Alternating Rock and Ambient tracks (poor transition smoothness in original order)
  const alternating = [
    { id: 'r1', artists: 'Artist Rock 1', score: 0.99, vector: { rock: 1, guitar: 0.8 } },
    { id: 'a1', artists: 'Artist Amb 1', score: 0.80, vector: { ambient: 1, drone: 0.8 } },
    { id: 'r2', artists: 'Artist Rock 2', score: 0.90, vector: { rock: 0.95, guitar: 0.85 } },
    { id: 'a2', artists: 'Artist Amb 2', score: 0.75, vector: { ambient: 0.95, drone: 0.85 } },
    { id: 'r3', artists: 'Artist Rock 3', score: 0.85, vector: { rock: 0.9, guitar: 0.9 } },
    { id: 'a3', artists: 'Artist Amb 3', score: 0.70, vector: { ambient: 0.9, drone: 0.9 } },
  ];

  const before = sequencer.computeTransitionSmoothness(alternating);
  const sequenced = sequencer.sequenceTracks(alternating);
  const after = sequencer.computeTransitionSmoothness(sequenced);

  assert.equal(sequenced.length, alternating.length);
  assert.deepEqual(
    new Set(sequenced.map((t) => t.id)),
    new Set(alternating.map((t) => t.id))
  );
  assert.equal(sequenced[0].id, 'r1', 'Should start at highest-scoring anchor track');
  assert.ok(
    after.avgSimilarity > before.avgSimilarity,
    `Expected sequenced avgSimilarity (${after.avgSimilarity}) > alternating (${before.avgSimilarity})`
  );

  // Back-to-back same-artist avoidance when alternatives exist
  const sameArtistCluster = [
    { id: 's1', artists: 'Radiohead', score: 1.0, vector: { alt: 1.0, rock: 0.5 } },
    { id: 's2', artists: 'Radiohead', score: 0.95, vector: { alt: 1.0, rock: 0.5 } },
    { id: 's3', artists: 'Thom Yorke', score: 0.9, vector: { alt: 0.95, rock: 0.45 } },
    { id: 's4', artists: 'Portishead', score: 0.85, vector: { alt: 0.9, rock: 0.4 } },
  ];
  const sep = sequencer.sequenceTracks(sameArtistCluster);
  const sepMetrics = sequencer.computeTransitionSmoothness(sep);
  assert.equal(
    sepMetrics.sameArtistTransitions,
    0,
    'Sequencer should avoid back-to-back same artist when alternatives exist'
  );
});

// ============================================================================
// 7. taxonomy.js — Canonicalization, Stopwords, Macro Families, Scripts & Formatting
// ============================================================================

test('taxonomy: canonicalizeTag strips diacritics, unifies synonyms, and drops junk/demonyms/decades', () => {
  assert.equal(taxonomy.canonicalizeTag('Reggaetón'), 'reggaeton');
  assert.equal(taxonomy.canonicalizeTag('Reguetón'), 'reggaeton');
  assert.equal(taxonomy.canonicalizeTag('Latin Trap'), 'trap latino');
  assert.equal(taxonomy.canonicalizeTag('Trap en Español'), 'trap latino');
  assert.equal(taxonomy.canonicalizeTag('Música Urbana'), 'urbano latino');
  assert.equal(taxonomy.canonicalizeTag('Latin Urban'), 'urbano latino');
  assert.equal(taxonomy.canonicalizeTag('Hip Hop'), 'hip-hop');
  assert.equal(taxonomy.canonicalizeTag('R&B'), 'rnb');
  assert.equal(taxonomy.canonicalizeTag('Japanese Rock'), 'j-rock');
  assert.equal(taxonomy.canonicalizeTag('Korean Pop'), 'k-pop');
  assert.equal(taxonomy.canonicalizeTag('Japanese Pop'), 'j-pop');
  assert.equal(taxonomy.canonicalizeTag('Rock en Español'), 'rock en espanol');
  assert.equal(taxonomy.canonicalizeTag('Spanish Rock'), 'rock en espanol');
  assert.equal(taxonomy.canonicalizeTag('Alt-Rock'), 'alternative rock');
  assert.equal(taxonomy.canonicalizeTag('Synth-Pop'), 'synthpop');
  assert.equal(taxonomy.canonicalizeTag('Dembow'), 'dembow');

  // Folksonomy junk, decades, nationalities/demonyms must return null
  const junk = [
    'seen live',
    'favorites',
    'spotify',
    'male vocalists',
    'female vocalists',
    'albums i own',
    'under 2000 listeners',
    'awesome',
    'love',
    'best',
    'grammy',
    'official',
    'fixme',
    '2008 universal fire victim',
    '90s',
    '00s',
    '2020s',
    '1994',
    'puerto rican',
    'colombian',
    'japanese',
    'korean',
    'british',
    'american',
    'uruguayan',
    'mexican',
    'argentine',
    'spanish',
    'latin',
    'all',
  ];
  for (const bad of junk) {
    assert.equal(taxonomy.canonicalizeTag(bad), null, `Expected junk tag "${bad}" to be dropped`);
  }
});

test('taxonomy: macro families stay sharp across distinct scenes and sanitizeWeightedTags applies provenance + umbrella dampening', () => {
  assert.deepEqual(taxonomy.getMacroGenres('reggaeton'), ['latin_urbano']);
  assert.deepEqual(taxonomy.getMacroGenres('trap latino'), ['latin_urbano']);
  assert.deepEqual(taxonomy.getMacroGenres('dembow'), ['latin_urbano']);
  assert.deepEqual(taxonomy.getMacroGenres('j-rock'), ['j_rock']);
  assert.deepEqual(taxonomy.getMacroGenres('k-pop'), ['k_pop']);
  assert.deepEqual(taxonomy.getMacroGenres('rock en espanol'), ['rock_latino']);
  assert.deepEqual(taxonomy.getMacroGenres('rock uruguayo'), ['rock_latino']);
  assert.deepEqual(taxonomy.getMacroGenres('alternative rock'), ['alt_indie_rock']);

  // Verify broad umbrella check
  assert.equal(taxonomy.isBroadUmbrellaTag('pop'), true);
  assert.equal(taxonomy.isBroadUmbrellaTag('rock'), true);
  assert.equal(taxonomy.isBroadUmbrellaTag('reggaeton'), false);
  assert.equal(taxonomy.isBroadUmbrellaTag('k-pop'), false);

  // Provenance weighting + folksonomy count<2 rejection + umbrella dampening
  const res = taxonomy.sanitizeWeightedTags([
    { name: 'Reggaetón', count: 10, isGenre: true },
    { name: 'Pop', count: 10, isGenre: true }, // broad umbrella -> 0.3x dampened
    { name: 'some random user note', count: 1, isGenre: false }, // dropped (count < 2 & unknown)
    { name: 'Trap Latino', count: 1, isGenre: false }, // kept at 0.35x because known genre
    { name: 'seen live', count: 50, isGenre: false }, // dropped (stopword)
    { name: 'All', source: 'deezer' }, // dropped
  ]);

  assert.equal(res.hasSpecificGenre, true);
  const byName = Object.fromEntries(res.tags.map((t) => [t.name, t]));
  assert.ok(byName.reggaeton && byName.reggaeton.isGenre === true);
  assert.ok(byName['trap latino'], 'Known subgenre folksonomy tag must be preserved');
  assert.equal(byName['some random user note'], undefined);
  assert.equal(byName['seen live'], undefined);
  assert.ok(
    byName.reggaeton.weight > byName.pop.weight * 3,
    'Specific genre must strongly outweigh dampened umbrella pop'
  );
  assert.ok(res.macros.some((m) => m.name === 'latin_urbano'));

  // Script detection & display formatting
  assert.equal(taxonomy.detectScript('凛として時雨'), 'ja');
  assert.equal(taxonomy.detectScript('봄날'), 'ko');
  assert.equal(taxonomy.detectScript('Bad Bunny'), 'latin');
  assert.equal(taxonomy.detectScript('Кино'), 'cyrillic');
  assert.equal(taxonomy.formatDisplayTag('trap latino'), 'Trap Latino');
  assert.equal(taxonomy.formatDisplayTag('rock en espanol'), 'Rock en Español');
  assert.equal(taxonomy.formatDisplayTag('j-rock'), 'J-Rock');
  assert.equal(taxonomy.formatDisplayTag('k-pop'), 'K-Pop');
  assert.equal(taxonomy.formatDisplayTag('rnb'), 'R&B');
  assert.equal(taxonomy.formatDisplayTag('hip-hop'), 'Hip-Hop');
});

// ============================================================================
// 8. Upgraded vectors.js — Block Normalization, genreSimilarity, blendVectors
// ============================================================================

test('vectors: buildEntityFeatureDoc & buildBlockNormalizedVectors isolate genres, reject era-only/empty docs, and keep Unicode safe', () => {
  assert.equal(vectors.normalizeToken('凛として時雨'), '凛として時雨');
  assert.equal(vectors.normalizeToken('봄날'), '봄날');
  assert.equal(vectors.normalizeToken('Reggaetón'), 'reggaeton');

  // Era-only / junk-only entities MUST return empty {} (never decade-only or co:self)
  const eraOnlyDoc = vectors.buildEntityFeatureDoc({
    tags: ['seen live', 'puerto rican', 'favorites'],
    releaseYear: 1994,
    coArtists: { other: 5.0 },
  });
  assert.deepEqual(eraOnlyDoc, {});

  // Real entities: Bad Bunny vs Feid vs El Alfa (dembow) vs BTS vs Radiohead vs TK vs Cuarteto de Nos
  const rawDocs = [
    {
      id: 'bad_bunny',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['Reggaetón', 'Trap Latino', 'Pop'],
        releaseYear: 2022,
        coArtists: { bts: 4.0, radiohead: 4.0 }, // MUST be excluded by default!
      }),
    },
    {
      id: 'feid',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['Reggaeton', 'Urbano Latino'],
        releaseYear: 2023,
      }),
    },
    {
      id: 'el_alfa',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['Dembow'],
        releaseYear: 2021,
      }),
    },
    {
      id: 'bts',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['K-Pop', 'Pop'],
        releaseYear: 2020,
        textForScript: '방탄소년단',
      }),
    },
    {
      id: 'radiohead',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['Alternative Rock', 'Art Rock', 'Rock'],
        releaseYear: 2007,
      }),
    },
    {
      id: 'tk',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['J-Rock', 'Post-Hardcore', 'Math Rock'],
        releaseYear: 2014,
        textForScript: '凛として時雨',
      }),
    },
    {
      id: 'cuarteto',
      tokens: vectors.buildEntityFeatureDoc({
        genres: ['Rock en Español', 'Rock Uruguayo', 'Rock'],
        releaseYear: 2012,
      }),
    },
    {
      id: 'untagged',
      tokens: {},
    },
  ];

  // Confirm co:* tokens were NOT injected into bad_bunny
  assert.equal(
    Object.keys(rawDocs[0].tokens).some((k) => k.startsWith('co:')),
    false,
    'co:* session tokens must not pollute content vectors by default'
  );

  const { vectors: vecs } = vectors.buildBlockNormalizedVectors(rawDocs);
  assert.deepEqual(vecs.untagged, {});
  assertClose(vectors.norm(vecs.bad_bunny), 1, 1e-9);

  // Within-family similarities are strong
  const bbFeid = vectors.genreSimilarity(vecs.bad_bunny, vecs.feid);
  const bbAlfa = vectors.genreSimilarity(vecs.bad_bunny, vecs.el_alfa);
  assert.ok(bbFeid > 0.55, `Bad Bunny <-> Feid genreSimilarity should be > 0.55, got ${bbFeid}`);
  assert.ok(bbAlfa >= 0.28, `Bad Bunny <-> El Alfa (same macro latin_urbano) should bridge >= 0.28, got ${bbAlfa}`);

  // Cross-genre similarities are tiny (< 0.10) even when sharing "pop"/"rock" umbrellas or 2020s era
  const bbBts = vectors.genreSimilarity(vecs.bad_bunny, vecs.bts);
  const bbRadiohead = vectors.genreSimilarity(vecs.bad_bunny, vecs.radiohead);
  const bbTk = vectors.genreSimilarity(vecs.bad_bunny, vecs.tk);
  const bbCuarteto = vectors.genreSimilarity(vecs.bad_bunny, vecs.cuarteto);
  assert.ok(bbBts < 0.1, `Bad Bunny <-> BTS must be < 0.10, got ${bbBts}`);
  assert.equal(bbRadiohead, 0);
  assert.equal(bbTk, 0);
  assert.equal(bbCuarteto, 0);

  // blendVectors combines non-empty weighted vectors and skips empty ones
  const blended = vectors.blendVectors([
    { vec: vecs.bad_bunny, weight: 0.7 },
    { vec: vecs.feid, weight: 0.3 },
    { vec: {}, weight: 1.0 },
  ]);
  assertClose(vectors.norm(blended), 1, 1e-9);
  assert.ok(vectors.genreSimilarity(blended, vecs.bad_bunny) > vectors.genreSimilarity(blended, vecs.feid));
});

// ============================================================================
// 9. Upgraded sessions.js — Windowed & Content-Gated PPMI + Track Signature Fatigue
// ============================================================================

test('sessions: windowed distance-decayed PPMI and content gating block eclectic cross-genre session leakage', () => {
  const { vectors: vecs } = vectors.buildBlockNormalizedVectors([
    { id: 'Bad Bunny', tokens: vectors.buildEntityFeatureDoc({ genres: ['Reggaeton', 'Trap Latino'] }) },
    { id: 'Feid', tokens: vectors.buildEntityFeatureDoc({ genres: ['Reggaeton', 'Urbano Latino'] }) },
    { id: 'BTS', tokens: vectors.buildEntityFeatureDoc({ genres: ['K-Pop'] }) },
    { id: 'Radiohead', tokens: vectors.buildEntityFeatureDoc({ genres: ['Alternative Rock', 'Art Rock'] }) },
    { id: 'TK', tokens: vectors.buildEntityFeatureDoc({ genres: ['J-Rock'] }) },
    { id: 'Cuarteto', tokens: vectors.buildEntityFeatureDoc({ genres: ['Rock en Español', 'Rock Uruguayo'] }) },
  ]);

  // Eclectic user shuffles all genres in the same sessions repeatedly
  const eclecticSession = [
    { artistName: 'Bad Bunny' },
    { artistName: 'Feid' },
    { artistName: 'BTS' },
    { artistName: 'Radiohead' },
    { artistName: 'TK' },
    { artistName: 'Cuarteto' },
  ];
  const repeatedSessions = [eclecticSession, eclecticSession, eclecticSession, eclecticSession];

  // Windowed PPMI prevents distant ends of the session (Bad Bunny <-> Cuarteto, dist=5) from linking
  const windowed = sessions.buildPpmiMatrix(repeatedSessions, null, {
    windowSize: 2,
    minCount: 2,
    shift: 0.2,
  });
  assert.equal((windowed['Bad Bunny'] && windowed['Bad Bunny'].Cuarteto) || 0, 0);

  // Content-gated PPMI zeroes EVEN ADJACENT cross-genre edges (Feid <-> BTS) while preserving Bad Bunny <-> Feid
  const gated = sessions.buildPpmiMatrix(repeatedSessions, null, {
    windowSize: 3,
    minCount: 2,
    shift: 0,
    entityVectors: vecs,
    minContentSimilarity: 0.15,
  });
  assert.ok(gated['Bad Bunny'] && gated['Bad Bunny'].Feid > 0, 'Same-genre session pair must survive gating');
  assert.equal((gated['Bad Bunny'] && gated['Bad Bunny'].BTS) || 0, 0, 'Cross-genre Bad Bunny <-> BTS must be zeroed');
  assert.equal((gated.Feid && gated.Feid.BTS) || 0, 0, 'Adjacent cross-genre Feid <-> BTS must be zeroed');
  assert.equal((gated.BTS && gated.BTS.Radiohead) || 0, 0, 'Adjacent cross-genre BTS <-> Radiohead must be zeroed');

  // filterPpmiByContent also cleans an already-built ungated PPMI matrix
  const cleaned = sessions.filterPpmiByContent(windowed, vecs, 0.15);
  assert.equal((cleaned.Feid && cleaned.Feid.BTS) || 0, 0);
});

test('sessions & scorer: trackSigs aligns ListenBrainz play fatigue with Deezer-expanded track IDs', () => {
  const now = 1700000000;
  const listens = [
    { recordingMbid: 'mb-rec-1', artistName: 'Bad Bunny', trackName: 'Tití Me Preguntó', listenedAt: now - 300 },
    { recordingMbid: 'mb-rec-1', artistName: 'Bad Bunny', trackName: 'Tití Me Preguntó', listenedAt: now - 600 },
    { recordingMbid: 'mb-rec-1', artistName: 'Bad Bunny', trackName: 'Tití Me Preguntó', listenedAt: now - 900 },
    { recordingMbid: 'mb-rec-1', artistName: 'Bad Bunny', trackName: 'Tití Me Preguntó', listenedAt: now - 1200 },
  ];
  const fatigue = sessions.computeFatigueScores(listens, now, 7);
  // Deezer track has a completely different trackKey ("track:dz:99999") and no accents
  const deezerTrack = {
    id: 'track:dz:99999',
    trackKey: 'track:dz:99999',
    artists: 'Bad Bunny',
    name: 'Titi Me Pregunto',
    vector: { 'genre:reggaeton': 1 },
  };
  const res = scorer.scoreCandidate(deezerTrack, {
    centroid: { 'genre:reggaeton': 1 },
    fatigueScores: fatigue,
  });
  assert.ok(res.components.fatigue > 0.7, `Expected trackSig fallback fatigue > 0.7, got ${res.components.fatigue}`);
});

// ============================================================================
// 10. Adversarial Bug-Report Regression Suite
//     ("90s Reggaeton & Trap Latino" containing TK, Radiohead, Cuarteto de Nos, BTS)
// ============================================================================

test('adversarial: eclectic 5-genre library + k=4 + 90s solo birth years + cross-genre sessions + exploration=0.85 produces 100% pure mixes & honest eras', () => {
  // Artists mirroring the exact user bug report:
  // - 4 Latin Urbano artists (born 1991-1994 -> previously mislabeled "90s" via MB beginYear!, actual albums 2020-2024)
  // - 3 UK Alt-Rock artists (Radiohead, Thom Yorke, Portishead)
  // - 3 J-Rock artists (TK from Ling Tosite Sigure, Ling Tosite Sigure, Asian Kung-Fu Generation)
  // - 3 Uruguayan / Latin Rock artists (El Cuarteto de Nos, Soda Stereo, Babasónicos)
  // - 3 K-Pop artists (BTS, BLACKPINK, Stray Kids) -> 5th genre with k=4!
  // - 2 completely untagged artists (zero-norm vectors)
  const artists = [
    // Group A: Reggaeton & Trap Latino (2020s releases; artists born in 1991-1994!)
    { id: 'bad_bunny', name: 'Bad Bunny', group: 'urbano', genres: ['Reggaetón', 'Trap Latino', 'Urbano Latino', 'Pop'], releaseYear: 2022, weight: 45 },
    { id: 'feid', name: 'Feid', group: 'urbano', genres: ['Reggaeton', 'Urbano Latino', 'Trap Latino'], releaseYear: 2023, weight: 32 },
    { id: 'rauw', name: 'Rauw Alejandro', group: 'urbano', genres: ['Reggaeton', 'Urbano Latino', 'Latin R&B'], releaseYear: 2021, weight: 28 },
    { id: 'karol_g', name: 'Karol G', group: 'urbano', genres: ['Reggaeton', 'Urbano Latino', 'Pop'], releaseYear: 2023, weight: 24 },
    // Group B: UK Alt-Rock (1990s-2000s)
    { id: 'radiohead', name: 'Radiohead', group: 'alt_rock', genres: ['Alternative Rock', 'Art Rock', 'Experimental Rock', 'Rock'], releaseYear: 1997, weight: 30 },
    { id: 'thom_yorke', name: 'Thom Yorke', group: 'alt_rock', genres: ['Art Rock', 'Alternative Rock', 'Glitch'], releaseYear: 2006, weight: 18 },
    { id: 'muse', name: 'Muse', group: 'alt_rock', genres: ['Alternative Rock', 'Art Rock', 'Progressive Rock'], releaseYear: 2003, weight: 16 },
    // Group C: J-Rock (2010s)
    { id: 'tk', name: 'TK from Ling Tosite Sigure', group: 'j_rock', genres: ['J-Rock', 'Post-Hardcore', 'Math Rock'], releaseYear: 2014, weight: 25, textForScript: '凛として時雨' },
    { id: 'lts', name: 'Ling Tosite Sigure', group: 'j_rock', genres: ['J-Rock', 'Post-Hardcore', 'Math Rock'], releaseYear: 2013, weight: 19, textForScript: '凛として時雨' },
    { id: 'akfg', name: 'ASIAN KUNG-FU GENERATION', group: 'j_rock', genres: ['J-Rock', 'Anime Rock', 'Japanese Alternative'], releaseYear: 2012, weight: 14 },
    // Group D: Rock en Español / Uruguayan Rock (2000s-2010s)
    { id: 'cuarteto', name: 'El Cuarteto de Nos', group: 'rock_latino', genres: ['Rock en Español', 'Rock Uruguayo', 'Latin Alternative', 'Rock'], releaseYear: 2012, weight: 22 },
    { id: 'soda', name: 'Soda Stereo', group: 'rock_latino', genres: ['Rock en Español', 'Rock Argentino', 'Latin Alternative'], releaseYear: 1990, weight: 17 },
    { id: 'babasonicos', name: 'Babasónicos', group: 'rock_latino', genres: ['Rock en Español', 'Rock Argentino', 'Latin Alternative'], releaseYear: 2008, weight: 13 },
    // Group E: K-Pop (5th distinct genre while k=4!)
    { id: 'bts', name: 'BTS', group: 'k_pop', genres: ['K-Pop', 'Pop', 'K-Hip-Hop'], releaseYear: 2020, weight: 12, textForScript: '방탄소년단' },
    { id: 'blackpink', name: 'BLACKPINK', group: 'k_pop', genres: ['K-Pop', 'Pop', 'Dance-Pop'], releaseYear: 2020, weight: 9 },
    { id: 'stray_kids', name: 'Stray Kids', group: 'k_pop', genres: ['K-Pop', 'K-Hip-Hop'], releaseYear: 2022, weight: 8 },
    // Untagged / junk-only artists
    { id: 'untagged_1', name: 'Local Indie Demo', group: 'untagged', genres: ['seen live', 'favorites', 'puerto rican'], releaseYear: 1995, weight: 10 },
    { id: 'untagged_2', name: 'Unknown Artist', group: 'untagged', genres: [], releaseYear: null, weight: 6 },
  ];

  // 1. Build clean block-normalized feature vectors
  const featureDocs = [];
  const entityTags = {};
  const entityYears = {};
  for (const a of artists) {
    const doc = vectors.buildEntityFeatureDoc({
      genres: a.genres,
      releaseYear: a.releaseYear,
      textForScript: a.textForScript,
    });
    featureDocs.push({ id: a.id, tokens: doc });
    entityTags[a.id] = a.genres;
    if (a.releaseYear) {
      entityYears[a.id] = a.releaseYear;
    }
  }
  const { vectors: entityVecs, df: globalDf } = vectors.buildBlockNormalizedVectors(featureDocs);

  // Untagged / junk-only artists MUST produce empty vectors
  assert.deepEqual(entityVecs.untagged_1, {});
  assert.deepEqual(entityVecs.untagged_2, {});

  // 2. Build eclectic cross-genre sessions & content-gated PPMI
  const eclecticSessions = [];
  for (let s = 0; s < 5; s += 1) {
    eclecticSessions.push([
      { artistKey: 'bad_bunny' },
      { artistKey: 'bts' },
      { artistKey: 'radiohead' },
      { artistKey: 'tk' },
      { artistKey: 'cuarteto' },
      { artistKey: 'feid' },
      { artistKey: 'rauw' },
    ]);
  }
  const artistPpmi = sessions.buildPpmiMatrix(eclecticSessions, (l) => l.artistKey, {
    windowSize: 3,
    minCount: 2,
    entityVectors: entityVecs,
    minContentSimilarity: 0.15,
  });

  // Verify eclectic cross-genre PPMI edges were eliminated
  assert.equal((artistPpmi.bad_bunny && artistPpmi.bad_bunny.bts) || 0, 0);
  assert.equal((artistPpmi.bad_bunny && artistPpmi.bad_bunny.radiohead) || 0, 0);
  assert.equal((artistPpmi.bad_bunny && artistPpmi.bad_bunny.tk) || 0, 0);
  assert.equal((artistPpmi.bad_bunny && artistPpmi.bad_bunny.cuarteto) || 0, 0);

  // 3. Adaptive outlier-rejecting spherical k-means with k=4 (fewer than 5 true genres!)
  const km = kmeans.sphericalKMeans(
    artists.map((a) => ({ id: a.id, vector: entityVecs[a.id], weight: a.weight })),
    4,
    { seed: 42, restarts: 5, compressWeights: true, minAssignSimilarity: 0.3 }
  );

  assert.equal(km.clusters.length, 4);
  // Untagged artists MUST be outliers (-1), NEVER in Cluster 0
  assert.equal(km.assignments.untagged_1, -1);
  assert.equal(km.assignments.untagged_2, -1);
  assert.ok(km.outliers.includes('untagged_1'));
  assert.ok(km.outliers.includes('untagged_2'));

  // Every cluster MUST be 100% single-genre pure (zero cross-genre merging despite 5 genres > k=4!)
  const groupById = Object.fromEntries(artists.map((a) => [a.id, a.group]));
  for (const cl of km.clusters) {
    const groupsInCluster = new Set(cl.itemIds.map((id) => groupById[id]));
    assert.equal(
      groupsInCluster.size,
      1,
      `Cluster ${cl.index} mixed incompatible groups: ${Array.from(groupsInCluster).join(', ')} (${cl.itemIds.join(', ')})`
    );
    assert.ok(cl.coherence >= 0.5, `Expected high cluster coherence >= 0.5, got ${cl.coherence}`);
  }

  // 4. Name clusters & verify "Reggaeton & Trap Latino" NEVER gets a "90s" (or needless "2020s") prefix
  const named = kmeans.nameClusters(km.clusters, entityTags, globalDf, {
    entityYears,
    topTagCount: 4,
  });
  const urbanoClusterIdx = km.clusters.findIndex((cl) => cl.itemIds.includes('bad_bunny'));
  assert.ok(urbanoClusterIdx !== -1, 'Urbano cluster must be surfaced in top 4');
  const urbanoTitle = named[urbanoClusterIdx].title;
  assert.ok(
    !urbanoTitle.includes('90s') && !urbanoTitle.includes('2020s'),
    `Urbano mix must not carry bogus "90s" or redundant "2020s" prefix, got "${urbanoTitle}"`
  );
  assert.ok(
    /reggaeton|trap latino|urbano latino/i.test(urbanoTitle),
    `Expected urbano genre label in title, got "${urbanoTitle}"`
  );

  // 5. Build global track candidate pool (including high-CF off-genre tracks, fatigued Bad Bunny tracks, & untagged CF recs)
  const allCandidates = [];
  for (const a of artists) {
    for (let t = 1; t <= 3; t += 1) {
      allCandidates.push({
        id: `${a.id}_t${t}`,
        trackKey: `${a.id}_t${t}`,
        artistKey: a.id,
        artists: a.name,
        name: `${a.name} Track ${t}`,
        album: `${a.name} Album`,
        group: a.group,
        genres: a.genres,
        releaseYear: a.releaseYear,
        vector: entityVecs[a.id],
        // Deliberately give off-genre & untagged tracks MAXIMUM CF score (1.0) to stress-test purity gate!
        cfScore: a.group === 'urbano' ? 0.25 : 1.0,
        // Deliberately heavily fatigue Bad Bunny tracks!
        fatigue: a.id === 'bad_bunny' ? 0.95 : 0.0,
      });
    }
  }

  // Circadian vector strongly biased toward Radiohead + BTS (simulating afternoon listening)
  const circadianVec = vectors.centroid([entityVecs.radiohead, entityVecs.bts], [1, 1]);

  // 6. Score -> MMR (at extreme explorationWeight = 0.85!) -> Sequence -> Track-verified naming for EVERY cluster
  const usedTitles = new Set();
  for (let cIdx = 0; cIdx < km.clusters.length; cIdx += 1) {
    const cl = km.clusters[cIdx];
    const clusterGroup = groupById[cl.itemIds[0]];

    const scored = scorer.scoreCandidatesForCluster(allCandidates, cl.centroid, {
      explorationWeight: 0.85,
      circadianVector: circadianVec, // MUST be ignored because useCircadian defaults to false
      ppmiMatrix: artistPpmi,
      seedKeys: cl.itemIds,
      minContentSimilarity: 0.3,
    });

    const reranked = mmr.mmrRerank(scored, {
      explorationWeight: 0.85,
      limit: 22, // Larger than cluster track count — MUST NOT backfill with off-genre tracks!
      maxPerArtist: 2,
      anchorVector: cl.centroid,
      minAnchorSimilarity: 0.3,
    });

    const sequenced = sequencer.sequenceTracks(reranked, { centroid: cl.centroid });
    assert.ok(sequenced.length > 0, `Cluster ${cIdx} should have coherent tracks`);

    // HARD PURITY ASSERTIONS:
    for (const trk of sequenced) {
      assert.equal(
        trk.group,
        clusterGroup,
        `Off-genre contamination! "${trk.artists}" (${trk.group}) leaked into ${clusterGroup} mix "${named[cIdx].title}"`
      );
      const gSim = vectors.genreSimilarity(trk.vector, cl.centroid);
      assert.ok(
        gSim >= 0.3,
        `Track "${trk.name}" had genreSimilarity ${gSim} < 0.30 in cluster ${cIdx}`
      );
    }

    // Track-verified naming
    const verifiedName = kmeans.nameMixFromTracks(sequenced, named[cIdx].title, usedTitles);
    if (clusterGroup === 'urbano') {
      assert.ok(!verifiedName.title.includes('90s'), `Track-verified title must not say 90s: "${verifiedName.title}"`);
      // Specifically assert none of the reported off-genre artists appear
      const mixArtists = new Set(sequenced.map((t) => t.artists));
      assert.equal(mixArtists.has('Radiohead'), false);
      assert.equal(mixArtists.has('TK from Ling Tosite Sigure'), false);
      assert.equal(mixArtists.has('El Cuarteto de Nos'), false);
      assert.equal(mixArtists.has('BTS'), false);
      // Confirm fatigued Bad Bunny still stayed in the mix rather than being displaced by off-genre tracks
      assert.equal(mixArtists.has('Bad Bunny'), true);
    }

    const smoothness = sequencer.computeTransitionSmoothness(sequenced, { centroid: cl.centroid });
    assert.ok(
      smoothness.avgGenreSimilarity >= 0.45,
      `Expected smooth transitions >= 0.45 in ${clusterGroup} mix, got ${smoothness.avgGenreSimilarity}`
    );
    assert.equal(smoothness.sameArtistTransitions, 0);
  }
});

test('kmeans: strict era naming requires >=60% coverage, >=70% decade share, IQR <= 10y, and suppresses needless 2020s', () => {
  // 1. Low coverage (only 1 of 4 artists has a year) -> NO decade prefix
  const lowCov = kmeans.nameClusters(
    [{ index: 0, items: [{ id: 'a1' }, { id: 'a2' }, { id: 'a3' }, { id: 'a4' }] }],
    {
      a1: ['shoegaze', 'dream pop'],
      a2: ['shoegaze', 'dream pop'],
      a3: ['shoegaze', 'dream pop'],
      a4: ['shoegaze', 'dream pop'],
    },
    null,
    { entityYears: { a1: 1993 } }
  );
  assert.equal(lowCov[0].decade, null);
  assert.ok(!lowCov[0].title.includes('90s'));

  // 2. Wide year spread (IQR > 10y: 1992, 1994, 2022, 2023) -> NO decade prefix
  const wideSpread = kmeans.nameClusters(
    [{ index: 0, items: [{ id: 'a1' }, { id: 'a2' }, { id: 'a3' }, { id: 'a4' }] }],
    {
      a1: ['reggaeton'],
      a2: ['reggaeton'],
      a3: ['reggaeton'],
      a4: ['reggaeton'],
    },
    null,
    { entityYears: { a1: 1992, a2: 1994, a3: 2022, a4: 2023 } }
  );
  assert.equal(wideSpread[0].decade, null);

  // 3. Genuine 1990s retro cluster (1991, 1993, 1994, 1996) -> gets "90s" prefix
  const retro = kmeans.nameClusters(
    [{ index: 0, items: [{ id: 'a1' }, { id: 'a2' }, { id: 'a3' }, { id: 'a4' }] }],
    {
      a1: ['shoegaze', 'dream pop'],
      a2: ['shoegaze', 'dream pop'],
      a3: ['shoegaze', 'noise pop'],
      a4: ['shoegaze', 'dream pop'],
    },
    null,
    { entityYears: { a1: 1991, a2: 1993, a3: 1994, a4: 1996 } }
  );
  assert.equal(retro[0].decade, '90s');
  assert.ok(retro[0].title.startsWith('90s '));

  // 4. Modern 2020s cluster alone -> suppresses redundant "2020s" prefix
  const modern = kmeans.nameClusters(
    [{ index: 0, items: [{ id: 'a1' }, { id: 'a2' }, { id: 'a3' }] }],
    {
      a1: ['reggaeton', 'trap latino'],
      a2: ['reggaeton', 'trap latino'],
      a3: ['reggaeton', 'urbano latino'],
    },
    null,
    { entityYears: { a1: 2021, a2: 2022, a3: 2024 } }
  );
  assert.equal(modern[0].decade, null);
  assert.ok(!modern[0].title.includes('2020s'));

  // 5. Parent-child redundancy deduplication: "Alternative Rock" + "Rock" must NOT produce "Alternative Rock & Rock"
  const dedup = kmeans.nameClusters(
    [{ index: 0, items: [{ id: 'r1' }, { id: 'r2' }] }],
    {
      r1: ['alternative rock', 'rock'],
      r2: ['alternative rock', 'rock'],
    }
  );
  assert.ok(
    !dedup[0].title.toLowerCase().includes('alternative rock & rock'),
    `Redundant parent/child title produced: "${dedup[0].title}"`
  );
});

test('mmr: anchorVector guard and clamped lambda prevent orthogonal outliers from winning at high explorationWeight', () => {
  const anchor = { 'genre:reggaeton': 0.7, 'genre:trap latino': 0.5, 'macro:latin_urbano': 0.5 };
  const candidates = [
    { id: 'u1', artist: 'Bad Bunny', score: 0.9, vector: { 'genre:reggaeton': 0.72, 'genre:trap latino': 0.48, 'macro:latin_urbano': 0.5 } },
    { id: 'u2', artist: 'Feid', score: 0.85, vector: { 'genre:reggaeton': 0.65, 'genre:urbano latino': 0.55, 'macro:latin_urbano': 0.52 } },
    { id: 'u3', artist: 'Rauw', score: 0.8, vector: { 'genre:reggaeton': 0.6, 'genre:latin rnb': 0.6, 'macro:latin_urbano': 0.52 } },
    { id: 'outlier_jrock', artist: 'TK', score: 0.7, vector: { 'genre:j-rock': 0.8, 'macro:j_rock': 0.6 } },
    { id: 'outlier_kpop', artist: 'BTS', score: 0.75, vector: { 'genre:k-pop': 0.8, 'macro:k_pop': 0.6 } },
  ];

  // resolveMmrLambda stays >= 0.55 even at explorationWeight = 0.95
  assert.ok(mmr.resolveMmrLambda({ explorationWeight: 0.95 }) >= 0.55);

  const selected = mmr.mmrRerank(candidates, {
    explorationWeight: 0.9,
    limit: 5,
    anchorVector: anchor,
    minAnchorSimilarity: 0.3,
  });

  const ids = selected.map((c) => c.id);
  assert.equal(ids.length, 3);
  assert.equal(ids[0], 'u1');
  assert.deepEqual(new Set(ids), new Set(['u1', 'u2', 'u3']));
  assert.equal(ids.includes('outlier_jrock'), false);
  assert.equal(ids.includes('outlier_kpop'), false);
});

test('taxonomy & vectors: cross-scene umbrella dampening keeps all 5 real-world noisy artists strictly < 0.25 while same-scene pairs stay >= 0.50', () => {
  assert.equal(taxonomy.canonicalizeTag('boy band'), null);
  assert.equal(taxonomy.canonicalizeTag('girl group'), null);

  // 1. Raw 5-artist noisy tag matrix
  const rawArtists = [
    { id: 'bad_bunny', tags: ['reggaeton', 'trap latino', 'pop', 'latin', 'hip hop', 'seen live', 'puerto rican'] },
    { id: 'bts', tags: ['k-pop', 'pop', 'hip hop', 'electronic', 'dance pop', 'korean', 'boy band'] },
    { id: 'radiohead', tags: ['alternative rock', 'art rock', 'electronic', 'rock', 'british', 'seen live'] },
    { id: 'cuarteto', tags: ['rock en español', 'alternative rock', 'pop rock', 'rock', 'latin', 'uruguayan'] },
    { id: 'tk', tags: ['j-rock', 'post-hardcore', 'math rock', 'alternative rock', 'rock', 'japanese'] },
  ];
  const rawDocs = rawArtists.map((a) => ({
    id: a.id,
    tokens: vectors.buildEntityFeatureDoc({ genres: a.tags }),
  }));
  const { vectors: rawVecs } = vectors.buildBlockNormalizedVectors(rawDocs);

  for (let i = 0; i < rawArtists.length; i += 1) {
    for (let j = i + 1; j < rawArtists.length; j += 1) {
      const a = rawArtists[i].id;
      const b = rawArtists[j].id;
      const sim = vectors.genreSimilarity(rawVecs[a], rawVecs[b]);
      assert.ok(sim < 0.25, `Raw noisy ${a} <-> ${b} must be < 0.25, got ${sim}`);
    }
  }

  // 2. 16-artist MB-count corpus with skewed counts (e.g. alternative rock count > rock en español on Cuarteto)
  const mbArtists = [
    { id: 'bad_bunny', tags: [{ name: 'reggaeton', count: 25, isGenre: true }, { name: 'trap latino', count: 18, isGenre: true }, { name: 'pop', count: 15, isGenre: true }, { name: 'hip hop', count: 10, isGenre: true }] },
    { id: 'feid', tags: [{ name: 'reggaeton', count: 18, isGenre: true }, { name: 'urbano latino', count: 12, isGenre: true }] },
    { id: 'mora', tags: [{ name: 'Reggaeton', source: 'deezer' }] },
    { id: 'bts', tags: [{ name: 'k-pop', count: 30, isGenre: true }, { name: 'pop', count: 25, isGenre: true }, { name: 'hip hop', count: 15, isGenre: true }, { name: 'electronic', count: 10, isGenre: true }, { name: 'dance pop', count: 18, isGenre: true }, { name: 'boy band', count: 20, isGenre: false }] },
    { id: 'blackpink', tags: [{ name: 'k-pop', count: 28, isGenre: true }, { name: 'pop', count: 20, isGenre: true }, { name: 'dance-pop', count: 16, isGenre: true }, { name: 'girl group', count: 18, isGenre: false }] },
    { id: 'radiohead', tags: [{ name: 'alternative rock', count: 40, isGenre: true }, { name: 'art rock', count: 30, isGenre: true }, { name: 'electronic', count: 20, isGenre: true }, { name: 'rock', count: 35, isGenre: true }] },
    { id: 'thom_yorke', tags: [{ name: 'art rock', count: 22, isGenre: true }, { name: 'alternative rock', count: 18, isGenre: true }, { name: 'electronic', count: 20, isGenre: true }] },
    { id: 'cuarteto', tags: [{ name: 'rock en español', count: 12, isGenre: true }, { name: 'alternative rock', count: 20, isGenre: true }, { name: 'pop rock', count: 15, isGenre: true }, { name: 'rock', count: 22, isGenre: true }] },
    { id: 'soda', tags: [{ name: 'rock en español', count: 25, isGenre: true }, { name: 'rock argentino', count: 18, isGenre: true }, { name: 'alternative rock', count: 14, isGenre: true }] },
    { id: 'tk', tags: [{ name: 'j-rock', count: 15, isGenre: true }, { name: 'post-hardcore', count: 14, isGenre: true }, { name: 'math rock', count: 14, isGenre: true }, { name: 'alternative rock', count: 16, isGenre: true }, { name: 'rock', count: 18, isGenre: true }] },
    { id: 'lts', tags: [{ name: 'j-rock', count: 18, isGenre: true }, { name: 'post-hardcore', count: 15, isGenre: true }, { name: 'math rock', count: 14, isGenre: true }] },
    { id: 'akfg', tags: [{ name: 'j-rock', count: 22, isGenre: true }, { name: 'anime rock', count: 10, isGenre: true }, { name: 'alternative rock', count: 18, isGenre: true }] },
  ];
  const mbDocs = mbArtists.map((a) => ({
    id: a.id,
    tokens: vectors.buildEntityFeatureDoc({ tags: a.tags }),
  }));
  const { vectors: mbVecs } = vectors.buildBlockNormalizedVectors(mbDocs);

  // Off-diagonal cross-scene pairs must all stay strictly < 0.25
  for (const [a, b] of [
    ['radiohead', 'cuarteto'],
    ['radiohead', 'tk'],
    ['bad_bunny', 'bts'],
    ['cuarteto', 'tk'],
    ['bts', 'radiohead'],
  ]) {
    const sim = vectors.genreSimilarity(mbVecs[a], mbVecs[b]);
    assert.ok(sim < 0.25, `MB-count cross-scene ${a} <-> ${b} must be < 0.25, got ${sim}`);
  }

  // Same-scene pairs must stay strong (>= 0.50)
  for (const [a, b] of [
    ['bad_bunny', 'feid'],
    ['bad_bunny', 'mora'],
    ['cuarteto', 'soda'],
    ['tk', 'lts'],
    ['tk', 'akfg'],
    ['radiohead', 'thom_yorke'],
    ['bts', 'blackpink'],
  ]) {
    const sim = vectors.genreSimilarity(mbVecs[a], mbVecs[b]);
    assert.ok(sim >= 0.5, `MB-count same-scene ${a} <-> ${b} must be >= 0.50, got ${sim}`);
  }
});

test('kmeans: adaptive guarded merge reunites same-genre sub-clusters on 4-genre 13-artist corpus without splitting Urbano or dropping Electronic', () => {
  const corpus = [
    { id: 'bad_bunny', g: 'urbano', w: 40, tags: ['reggaeton', 'trap latino', 'pop'] },
    { id: 'rauw', g: 'urbano', w: 30, tags: ['reggaeton', 'trap latino'] },
    { id: 'feid', g: 'urbano', w: 28, tags: ['reggaeton', 'urbano latino'] },
    { id: 'mora', g: 'urbano', w: 20, tags: [{ name: 'Reggaeton', source: 'deezer' }] },
    { id: 'miles', g: 'jazz', w: 25, tags: ['jazz', 'modal jazz', 'cool jazz'] },
    { id: 'evans', g: 'jazz', w: 22, tags: ['jazz', 'cool jazz', 'piano jazz'] },
    { id: 'coltrane', g: 'jazz', w: 20, tags: ['jazz', 'modal jazz', 'hard bop'] },
    { id: 'aphex', g: 'electronic', w: 18, tags: ['idm', 'ambient techno', 'braindance'] },
    { id: 'boc', g: 'electronic', w: 17, tags: ['idm', 'ambient techno', 'downtempo'] },
    { id: 'autechre', g: 'electronic', w: 15, tags: ['idm', 'glitch', 'ambient techno'] },
    { id: 'tk', g: 'jrock', w: 24, tags: ['j-rock', 'post-hardcore', 'math rock', 'alternative rock'] },
    { id: 'lts', g: 'jrock', w: 20, tags: ['j-rock', 'post-hardcore', 'math rock'] },
    { id: 'akg', g: 'jrock', w: 16, tags: ['j-rock', 'anime rock', 'alternative rock'] },
  ];
  const docs = corpus.map((a) => ({
    id: a.id,
    tokens: vectors.buildEntityFeatureDoc({ tags: a.tags }),
  }));
  const { vectors: vecs } = vectors.buildBlockNormalizedVectors(docs);
  const res = kmeans.sphericalKMeans(
    corpus.map((a) => ({ id: a.id, vector: vecs[a.id], weight: a.w })),
    4,
    { adaptive: true, useGenreSimilarity: true, seed: 42 }
  );

  assert.equal(res.clusters.length, 4);
  assert.deepEqual(res.outliers, []);

  const groupById = Object.fromEntries(corpus.map((a) => [a.id, a.g]));
  const seenGroups = new Set();
  for (const cl of res.clusters) {
    const groups = new Set(cl.itemIds.map((id) => groupById[id]));
    assert.equal(groups.size, 1, `Cluster mixed genres: ${cl.itemIds.join(', ')}`);
    seenGroups.add(Array.from(groups)[0]);
  }
  assert.deepEqual(seenGroups, new Set(['urbano', 'jazz', 'electronic', 'jrock']));
});
