'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');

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

  // Mixed 0-norm and valid vectors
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
  assert.equal(typeof mixedRes.assignments.zero, 'number');
  assert.ok(Number.isFinite(mixedRes.inertia));

  // All 0-norm vectors
  const allZeroRes = kmeans.sphericalKMeans(
    [
      { id: 'z1', vector: {} },
      { id: 'z2', vector: { a: 0 } },
    ],
    3
  );
  assert.equal(allZeroRes.clusters.length, 1);
  assert.equal(allZeroRes.clusters[0].size, 2);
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

test('scorer: scoreCandidate verifies exact hybrid formula alpha*cos + beta*cf + gamma*time + delta*co - eta*fatigue', () => {
  const weights = {
    alpha: 0.4,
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
  };

  const res = scorer.scoreCandidate(candidate, context, weights);
  assertClose(res.components.content, 0.6, 1e-12);
  assertClose(res.components.cf, 0.7, 1e-12);
  assertClose(res.components.time, 0.8, 1e-12);
  assertClose(res.components.cooccurrence, 0.5, 1e-12);
  assertClose(res.components.fatigue, 0.2, 1e-12);

  const expected = 0.4 * 0.6 + 0.25 * 0.7 + 0.15 * 0.8 + 0.2 * 0.5 - 0.35 * 0.2;
  assertClose(res.score, expected, 1e-12);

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
