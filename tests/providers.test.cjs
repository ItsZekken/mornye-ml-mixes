'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');

const lb = require('../src/providers/listenbrainz');
const mb = require('../src/providers/musicbrainz');
const dz = require('../src/providers/deezer');

const TEST_USER = 'ItsZekken';

function createMockCtx(handler) {
  const cache = new Map();
  const requests = [];
  const sleeps = [];
  const logs = [];

  const ctx = {
    httpGet(url, headers) {
      requests.push({ url, headers: Object.assign({}, headers || {}) });
      return handler(url, headers || {}, requests.length);
    },
    cacheGet(key) {
      if (!cache.has(key)) return undefined;
      return cache.get(key).value;
    },
    cacheSet(key, value, ttlSec) {
      cache.set(key, { value, ttlSec });
    },
    sleep(ms) {
      sleeps.push(ms);
    },
    log: {
      debug: (m) => logs.push({ level: 'debug', m }),
      info: (m) => logs.push({ level: 'info', m }),
      warn: (m) => logs.push({ level: 'warn', m }),
      error: (m) => logs.push({ level: 'error', m }),
    },
  };

  return { ctx, cache, requests, sleeps, logs };
}

function makeRawListen(idx, ts) {
  return {
    listened_at: ts,
    track_metadata: {
      track_name: `Track ${idx}`,
      artist_name: `Artist ${idx % 5}`,
      release_name: `Album ${idx % 3}`,
      mbid_mapping: {
        recording_mbid: `11111111-1111-1111-1111-${String(idx).padStart(12, '0')}`,
        artist_mbids: [`22222222-2222-2222-2222-${String(idx % 5).padStart(12, '0')}`],
        release_mbid: `33333333-3333-3333-3333-${String(idx % 3).padStart(12, '0')}`,
        release_group_mbid: `44444444-4444-4444-4444-${String(idx % 3).padStart(12, '0')}`,
      },
    },
  };
}

// ============================================================================
// 1. ListenBrainz provider
// ============================================================================

test('listenbrainz: fetchListens paginates via max_ts up to history_limit and caches result', () => {
  const baseTs = 1766500000;
  // Build 260 synthetic listens in descending timestamp order
  const allListens = [];
  for (let i = 0; i < 260; i++) {
    allListens.push(makeRawListen(i, baseTs - i * 240));
  }

  const { ctx, requests } = createMockCtx((url) => {
    const parsed = new URL(url);
    assert.equal(parsed.pathname, `/1/user/${TEST_USER}/listens`);
    const count = Number(parsed.searchParams.get('count') || 100);
    const maxTsParam = parsed.searchParams.get('max_ts');
    const maxTs = maxTsParam ? Number(maxTsParam) : Infinity;
    const slice = allListens.filter((l) => l.listened_at < maxTs).slice(0, count);
    return {
      status: 200,
      body: JSON.stringify({ payload: { count: slice.length, listens: slice } }),
    };
  });

  const listens = lb.fetchListens(ctx, TEST_USER, 250);
  assert.equal(listens.length, 250);
  assert.equal(requests.length, 3, 'Should make 3 paginated requests (100 + 100 + 50)');
  assert.ok(!requests[0].url.includes('max_ts='));
  assert.ok(requests[1].url.includes('max_ts='));
  assert.ok(requests[2].url.includes('max_ts='));
  assert.equal(listens[0].trackName, 'Track 0');
  assert.equal(listens[0].artistMbids.length, 1);

  // Second call hits cache with zero additional HTTP calls
  const cached = lb.fetchListens(ctx, TEST_USER, 250);
  assert.equal(cached.length, 250);
  assert.equal(requests.length, 3);
});

test('listenbrainz: validateUser distinguishes existing user, 404 unknown user, and 0-listen user', () => {
  // 1. Existing active user ItsZekken
  const okMock = createMockCtx((url) => {
    if (url.endsWith('/listen-count')) {
      return { status: 200, body: JSON.stringify({ payload: { count: 420 } }) };
    }
    return {
      status: 200,
      body: JSON.stringify({ payload: { listens: [makeRawListen(1, 1766500000)] } }),
    };
  });
  const okRes = lb.validateUser(okMock.ctx, TEST_USER);
  assert.equal(okRes.valid, true);
  assert.equal(okRes.exists, true);
  assert.equal(okRes.username, TEST_USER);
  assert.equal(okRes.listenCount, 420);
  assert.equal(okRes.hasListens, true);
  assert.equal(okRes.sampleListens.length, 1);

  // 2. 404 non-existent user
  const notFoundMock = createMockCtx(() => ({ status: 404, body: '{"error":"User not found"}' }));
  const nfRes = lb.validateUser(notFoundMock.ctx, 'nonexistent_user_xyz');
  assert.equal(nfRes.valid, false);
  assert.equal(nfRes.exists, false);
  assert.ok(nfRes.error && nfRes.error.includes('not found'));

  // 3. Existing user with 0 listens
  const zeroMock = createMockCtx((url) => {
    if (url.endsWith('/listen-count')) {
      return { status: 200, body: JSON.stringify({ payload: { count: 0 } }) };
    }
    return { status: 200, body: JSON.stringify({ payload: { listens: [] } }) };
  });
  const zeroRes = lb.validateUser(zeroMock.ctx, 'FreshNewUser');
  assert.equal(zeroRes.exists, true);
  assert.equal(zeroRes.hasListens, false);
  assert.equal(zeroRes.valid, false);
  assert.equal(zeroRes.listenCount, 0);
});

test('listenbrainz: 204 No Content clean fallback on stats and CF recommendations', () => {
  const { ctx } = createMockCtx(() => ({ status: 204, body: '' }));
  assert.deepEqual(lb.fetchTopArtists(ctx, TEST_USER, 'this_month'), []);
  assert.deepEqual(lb.fetchTopReleaseGroups(ctx, TEST_USER, 'all_time'), []);
  assert.deepEqual(lb.fetchCfRecommendations(ctx, TEST_USER, 100), []);
});

test('listenbrainz: Labs similar-artists defaults to per-seed GET, supports batch=true with 4xx and missing-reference_mbid fallbacks', () => {
  const seedA = 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa';
  const seedB = 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb';
  const sim1 = 'cccccccc-cccc-cccc-cccc-cccccccccccc';
  const sim2 = 'dddddddd-dddd-dddd-dddd-dddddddddddd';

  // 1. Default behavior (batch: false): 1 seed per GET, cached under lb:v2:similar:
  const defaultMock = createMockCtx((url) => {
    const parsed = new URL(url);
    const mbids = parsed.searchParams.getAll('artist_mbids');
    assert.equal(mbids.length, 1, 'Default fetchSimilarArtists must query 1 seed per GET');
    if (mbids[0] === seedA) {
      return { status: 200, body: JSON.stringify([{ artist_mbid: sim1, name: 'Similar One', score: 80 }]) };
    }
    return { status: 200, body: JSON.stringify([{ artist_mbid: sim2, name: 'Similar Two', score: 60 }]) };
  });
  const defaultRes = lb.fetchSimilarArtists(defaultMock.ctx, [seedA, seedB]);
  assert.equal(defaultMock.requests.length, 2);
  assert.equal(defaultRes.length, 2);
  assert.deepEqual(defaultRes[0].referenceMbids, [seedA]);
  assert.deepEqual(defaultRes[1].referenceMbids, [seedB]);
  assert.ok(
    Array.from(defaultMock.cache.keys()).some((k) => k.startsWith('lb:v2:similar:')),
    'Must cache under lb:v2:similar: prefix'
  );

  // 2. Explicit batch: true with reference_mbid present
  const batchMock = createMockCtx((url) => {
    assert.ok(url.startsWith(`${lb.LABS_BASE}/similar-artists/json?`));
    assert.ok(url.includes(`artist_mbids=${seedA}`));
    assert.ok(url.includes(`artist_mbids=${seedB}`));
    return {
      status: 200,
      body: JSON.stringify([
        { artist_mbid: sim1, name: 'Similar One', score: 80, reference_mbid: seedA },
        { artist_mbid: sim1, name: 'Similar One', score: 40, reference_mbid: seedB },
        { artist_mbid: sim2, name: 'Similar Two', score: 60, reference_mbid: seedB },
        { artist_mbid: seedA, name: 'Seed Echo', score: 100, reference_mbid: seedB }, // excluded by default
      ]),
    };
  });
  const batchRes = lb.fetchSimilarArtists(batchMock.ctx, [seedA, seedB], { batch: true });
  assert.equal(batchMock.requests.length, 1);
  assert.equal(batchRes.length, 2, 'Seed artist must be excluded by default');
  assert.equal(batchRes[0].artistMbid, sim1);
  assert.equal(batchRes[0].score, 1);
  assert.deepEqual(batchRes[0].referenceMbids.sort(), [seedA, seedB].sort());

  // 3. Explicit batch: true with missing reference_mbid -> MUST NOT poison chunk[0] or negatively cache seedB
  const ambiguousMock = createMockCtx((url) => {
    const parsed = new URL(url);
    const mbids = parsed.searchParams.getAll('artist_mbids');
    if (mbids.length > 1) {
      // Labs returns rows without reference_mbid
      return {
        status: 200,
        body: JSON.stringify([
          { artist_mbid: sim1, name: 'Reggaeton Peer', score: 90 },
          { artist_mbid: sim2, name: 'J-Rock Peer', score: 85 },
        ]),
      };
    }
    if (mbids[0] === seedA) {
      return { status: 200, body: JSON.stringify([{ artist_mbid: sim1, name: 'Reggaeton Peer', score: 90 }]) };
    }
    return { status: 200, body: JSON.stringify([{ artist_mbid: sim2, name: 'J-Rock Peer', score: 85 }]) };
  });
  const ambigRes = lb.fetchSimilarArtists(ambiguousMock.ctx, [seedA, seedB], { batch: true });
  assert.equal(ambiguousMock.requests.length, 3, '1 ambiguous batch + 2 clean per-MBID fallback requests');
  const reggaetonPeer = ambigRes.find((r) => r.artistMbid === sim1);
  const jrockPeer = ambigRes.find((r) => r.artistMbid === sim2);
  assert.deepEqual(reggaetonPeer.referenceMbids, [seedA], 'seedA must only own its own similar artist');
  assert.deepEqual(jrockPeer.referenceMbids, [seedB], 'seedB must NOT be negatively cached and must own its own similar artist');

  // 4. 400 on batch -> graceful fallback to per-MBID GET
  const fallbackMock = createMockCtx((url) => {
    const parsed = new URL(url);
    const mbids = parsed.searchParams.getAll('artist_mbids');
    if (mbids.length > 1) {
      return { status: 400, body: '{"error":"bad batch"}' };
    }
    if (mbids[0] === seedA) {
      return {
        status: 200,
        body: JSON.stringify([{ artist_mbid: sim1, name: 'Recovered Artist', score: 50 }]),
      };
    }
    return { status: 204, body: '' };
  });
  const fbRes = lb.fetchSimilarArtists(fallbackMock.ctx, [seedA, seedB], { batch: true });
  assert.equal(fallbackMock.requests.length, 3, '1 failed batch + 2 single-MBID requests');
  assert.equal(fbRes.length, 1);
  assert.equal(fbRes[0].artistName, 'Recovered Artist');
});

// ============================================================================
// 2. MusicBrainz provider
// ============================================================================

test('musicbrainz: sends identifiable User-Agent, caches hits without spending budget, and enforces budget cap', () => {
  const mbid1 = '11111111-2222-3333-4444-555555555555';
  const mbid2 = '22222222-3333-4444-5555-666666666666';
  const mbid3 = '33333333-4444-5555-6666-777777777777';

  const { ctx, requests, sleeps } = createMockCtx((url) => {
    if (url.includes(mbid1)) {
      return {
        status: 200,
        body: JSON.stringify({
          id: mbid1,
          name: 'Radiohead',
          country: 'GB',
          'life-span': { begin: '1985', ended: false },
          genres: [{ name: 'alternative rock', count: 25 }],
          tags: [{ name: 'art rock', count: 15 }],
        }),
      };
    }
    return {
      status: 200,
      body: JSON.stringify({
        id: mbid2,
        name: 'Slowdive',
        genres: [{ name: 'shoegaze', count: 30 }],
      }),
    };
  });

  const budget = mb.createRequestBudget({ maxRequests: 2, minIntervalMs: 0 });

  const artist1 = mb.getArtistMetadata(ctx, { mbid: mbid1 }, { budget });
  assert.equal(artist1.name, 'Radiohead');
  assert.equal(artist1.beginYear, 1985);
  assert.ok(artist1.tagNames.includes('alternative rock'));
  assert.equal(requests.length, 1);
  assert.equal(requests[0].headers['User-Agent'], mb.USER_AGENT);
  assert.equal(budget.used, 1);

  // Persistent cache hit: zero network call and zero budget spend
  const artist1Cached = mb.getArtistMetadata(ctx, { mbid: mbid1 }, { budget });
  assert.equal(artist1Cached.name, 'Radiohead');
  assert.equal(requests.length, 1);
  assert.equal(budget.used, 1);
  assert.equal(sleeps.length, 0);

  // Spend second (last) budget slot
  const artist2 = mb.getArtistMetadata(ctx, { mbid: mbid2 }, { budget });
  assert.equal(artist2.name, 'Slowdive');
  assert.equal(budget.used, 2);
  assert.equal(requests.length, 2);

  // Third uncached lookup must be skipped because budget cap (2) is reached
  const artist3 = mb.getArtistMetadata(ctx, { mbid: mbid3 }, { budget });
  assert.equal(artist3, null);
  assert.equal(requests.length, 2, 'Must not make HTTP call after budget is exhausted');
});

test('musicbrainz: graceful fallback on 429, 503, and malformed JSON, plus getCoverArtUrl', () => {
  const rgMbid = 'aaaaaaaa-1111-2222-3333-bbbbbbbbbbbb';
  assert.equal(
    mb.getCoverArtUrl(rgMbid),
    `https://coverartarchive.org/release-group/${rgMbid}/front-500`
  );
  assert.equal(
    mb.getCoverArtUrl(rgMbid, 'full'),
    `https://coverartarchive.org/release-group/${rgMbid}/front`
  );
  assert.equal(mb.getCoverArtUrl(''), null);

  // 429
  const m429 = createMockCtx(() => ({ status: 429, headers: { 'Retry-After': '1' }, body: '' }));
  assert.equal(
    mb.getReleaseGroupMetadata(m429.ctx, { mbid: rgMbid }, { budget: mb.createRequestBudget({ minIntervalMs: 0 }) }),
    null
  );
  assert.ok(m429.sleeps.length >= 1, 'Should back off via sleep on 429');

  // 503
  const m503 = createMockCtx(() => ({ status: 503, body: 'Service Unavailable' }));
  assert.equal(
    mb.getArtistMetadata(m503.ctx, { mbid: rgMbid }, { budget: mb.createRequestBudget({ minIntervalMs: 0 }) }),
    null
  );

  // Malformed JSON
  const mBad = createMockCtx(() => ({ status: 200, body: '{not-valid-json' }));
  assert.equal(
    mb.getRecordingMetadata(mBad.ctx, { mbid: rgMbid }, { budget: mb.createRequestBudget({ minIntervalMs: 0 }) }),
    null
  );
});

// ============================================================================
// 3. Deezer provider
// ============================================================================

test('deezer: searchTrack handles diacritics, feat., remaster stripping, karaoke penalty, and ISRC enrichment', () => {
  const { ctx, requests } = createMockCtx((url) => {
    if (url.includes('/search/track?')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [
            {
              id: 9001,
              title: 'Hyperballad (Karaoke Version)',
              artist: { id: 99, name: 'Karaoke Stars' },
              album: { id: 88, title: 'Bjork Tribute' },
              duration: 320,
              rank: 1000,
            },
            {
              id: 1001,
              title: 'Hyperballad (2015 Remastered)',
              artist: { id: 42, name: 'Björk' },
              album: {
                id: 500,
                title: 'Post',
                cover_xl: 'https://cdn-images.dzcdn.net/post-xl.jpg',
              },
              duration: 321,
              rank: 650000,
            },
          ],
        }),
      };
    }
    if (url.endsWith('/track/1001')) {
      return {
        status: 200,
        body: JSON.stringify({
          id: 1001,
          title: 'Hyperballad',
          artist: { id: 42, name: 'Björk' },
          album: {
            id: 500,
            title: 'Post',
            cover_xl: 'https://cdn-images.dzcdn.net/post-xl.jpg',
            release_date: '1995-06-13',
          },
          duration: 321,
          isrc: 'GBBKS9500123',
          track_position: 2,
          disk_number: 1,
        }),
      };
    }
    return { status: 404, body: '' };
  });

  const track = dz.searchTrack(ctx, {
    title: 'Hyperballad (feat. Someone) - Remastered',
    artist: 'Bjork',
    album: 'Post (Deluxe Edition)',
  });

  assert.ok(track, 'Should resolve canonical non-karaoke track despite diacritics/feat/remaster');
  assert.equal(track.deezerId, '1001');
  assert.equal(track.isrc, 'GBBKS9500123');
  assert.equal(track.durationMs, 321000);
  assert.equal(track.coverUrl, 'https://cdn-images.dzcdn.net/post-xl.jpg');
  assert.ok(requests.some((r) => r.url.endsWith('/track/1001')), 'Should fetch /track/{id} for ISRC');

  // Verify karaoke penalty directly via scoreTrackMatch
  const canonScore = dz.scoreTrackMatch(
    { title: 'Hyperballad', artist: 'Björk' },
    { title: 'Hyperballad', artistName: 'Björk', albumTitle: 'Post' }
  );
  const karaokeScore = dz.scoreTrackMatch(
    { title: 'Hyperballad', artist: 'Björk' },
    { title: 'Hyperballad (Karaoke Version)', artistName: 'Björk', albumTitle: 'Karaoke Hits' }
  );
  assert.ok(canonScore > karaokeScore + 0.25, 'Karaoke candidate must receive strong penalty');
});

test('deezer: getAlbumTracks, getArtistTopTracks, and enrichTracksWithIsrc', () => {
  const { ctx } = createMockCtx((url) => {
    if (url.endsWith('/album/500')) {
      return {
        status: 200,
        body: JSON.stringify({
          id: 500,
          title: 'In Rainbows',
          artist: { id: 10, name: 'Radiohead' },
          release_date: '2007-10-10',
          nb_tracks: 2,
          record_type: 'album',
          genres: { data: [{ name: 'Alternative' }] },
          cover_xl: 'https://cdn-images.dzcdn.net/inrainbows-xl.jpg',
        }),
      };
    }
    if (url.includes('/album/500/tracks')) {
      return {
        status: 200,
        body: JSON.stringify({
          total: 2,
          data: [
            { id: 7001, title: '15 Step', artist: { id: 10, name: 'Radiohead' }, duration: 237 },
            { id: 7002, title: 'Bodysnatchers', artist: { id: 10, name: 'Radiohead' }, duration: 242 },
          ],
        }),
      };
    }
    if (url.endsWith('/track/7001')) {
      return {
        status: 200,
        body: JSON.stringify({ id: 7001, title: '15 Step', artist: { id: 10, name: 'Radiohead' }, duration: 237, isrc: 'GBAYE0701234', track_position: 1 }),
      };
    }
    if (url.endsWith('/track/7002')) {
      return {
        status: 200,
        body: JSON.stringify({ id: 7002, title: 'Bodysnatchers', artist: { id: 10, name: 'Radiohead' }, duration: 242, isrc: 'GBAYE0701235', track_position: 2 }),
      };
    }
    if (url.includes('/search/artist?')) {
      return {
        status: 200,
        body: JSON.stringify({ data: [{ id: 10, name: 'Radiohead', nb_fan: 5000000 }] }),
      };
    }
    if (url.includes('/artist/10/top')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [
            { id: 7001, title: '15 Step', artist: { id: 10, name: 'Radiohead' }, album: { id: 500, title: 'In Rainbows' }, duration: 237 },
          ],
        }),
      };
    }
    return { status: 404, body: '' };
  });

  const albumRes = dz.getAlbumTracks(ctx, '500', { resolveIsrcs: true });
  assert.ok(albumRes.album);
  assert.equal(albumRes.album.title, 'In Rainbows');
  assert.equal(albumRes.album.year, 2007);
  assert.equal(albumRes.tracks.length, 2);
  assert.equal(albumRes.tracks[0].isrc, 'GBAYE0701234');
  assert.equal(albumRes.tracks[0].coverUrl, 'https://cdn-images.dzcdn.net/inrainbows-xl.jpg');
  assert.equal(albumRes.tracks[1].trackNumber, 2);

  const top = dz.getArtistTopTracks(ctx, 'Radiohead', 5);
  assert.equal(top.length, 1);
  assert.equal(top[0].title, '15 Step');
});

test('deezer: searchAlbum handles diacritics, edition tags, karaoke penalty, and /album/{id} enrichment', () => {
  const { ctx, requests } = createMockCtx((url) => {
    if (url.includes('/search/album?')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [
            {
              id: 8801,
              title: 'Homogenic (Karaoke Tribute)',
              artist: { id: 999, name: 'Karaoke Orchestra' },
              record_type: 'album',
            },
            {
              id: 8802,
              title: 'Homogenic (Deluxe Edition)',
              artist: { id: 42, name: 'Björk' },
              record_type: 'album',
              cover_xl: 'https://cdn-images.dzcdn.net/homogenic-xl.jpg',
            },
          ],
        }),
      };
    }
    if (url.endsWith('/album/8802')) {
      return {
        status: 200,
        body: JSON.stringify({
          id: 8802,
          title: 'Homogenic',
          artist: { id: 42, name: 'Björk' },
          release_date: '1997-09-22',
          label: 'One Little Indian',
          nb_tracks: 10,
          record_type: 'album',
          genres: { data: [{ name: 'Electronic' }, { name: 'Art Pop' }] },
          cover_xl: 'https://cdn-images.dzcdn.net/homogenic-xl.jpg',
        }),
      };
    }
    return { status: 404, body: '' };
  });

  const album = dz.searchAlbum(ctx, {
    title: 'Homogenic (2015 Remastered)',
    artist: 'Bjork',
  });

  assert.ok(album);
  assert.equal(album.albumId, '8802');
  assert.equal(album.year, 1997);
  assert.equal(album.label, 'One Little Indian');
  assert.deepEqual(album.genres, ['Electronic', 'Art Pop']);
  assert.ok(requests.some((r) => r.url.endsWith('/album/8802')), 'Should enrich album via /album/{id}');
});

test('deezer: handles { error } JSON envelopes and thrown network failures gracefully', () => {
  // Deezer DataException (code 800 inside HTTP 200)
  const dataErr = createMockCtx(() => ({
    status: 200,
    body: JSON.stringify({ error: { type: 'DataException', message: 'no data', code: 800 } }),
  }));
  assert.equal(dz.getTrackById(dataErr.ctx, '999999999'), null);

  // Deezer QuotaException (code 4 inside HTTP 200)
  const quotaErr = createMockCtx(() => ({
    status: 200,
    body: JSON.stringify({ error: { type: 'QuotaException', message: 'Quota limit exceeded', code: 4 } }),
  }));
  assert.equal(dz.searchAlbum(quotaErr.ctx, { title: 'Post', artist: 'Björk' }), null);
  assert.ok(quotaErr.sleeps.length >= 1, 'QuotaException should retry with sleep backoff');

  // Network exception thrown by httpGet
  const netErr = createMockCtx(() => {
    throw new Error('ECONNRESET');
  });
  assert.equal(dz.searchTrack(netErr.ctx, { title: 'Test', artist: 'Artist' }), null);
  assert.deepEqual(dz.getArtistTopTracks(netErr.ctx, 10, 5), []);
});

// ============================================================================
// 4. v2 Provider Upgrades: LB Bulk Metadata, MB Cache Hygiene, Deezer Enhancements
// ============================================================================

test('listenbrainz: normalizeListen preserves artistCredits, isrc, durationMs, caaReleaseMbid, and userTags', () => {
  const recMbid = '11111111-1111-4111-8111-000000000001';
  const art1 = '22222222-2222-4222-8222-000000000001';
  const art2 = '22222222-2222-4222-8222-000000000002';
  const caaRel = '33333333-3333-4333-8333-000000000009';

  const normalized = lb.normalizeListen({
    listened_at: 1766500100,
    track_metadata: {
      track_name: 'Dakiti',
      artist_name: 'Bad Bunny & Jhayco',
      release_name: 'El Último Tour del Mundo',
      mbid_mapping: {
        recording_mbid: recMbid,
        caa_release_mbid: caaRel,
        artists: [
          { artist_credit_name: 'Bad Bunny', artist_mbid: art1, join_phrase: ' & ' },
          { artist_credit_name: 'Jhayco', artist_mbid: art2, join_phrase: '' },
        ],
      },
      additional_info: {
        isrc: 'qzmhz2000123',
        duration_ms: 205090,
        tags: ['reggaeton', 'urbano latino', 'Reggaeton'],
      },
    },
  });

  assert.equal(normalized.trackName, 'Dakiti');
  assert.equal(normalized.isrc, 'QZMHZ2000123');
  assert.equal(normalized.durationMs, 205090);
  assert.equal(normalized.caaReleaseMbid, caaRel);
  assert.deepEqual(normalized.artistCredits, [
    { name: 'Bad Bunny', mbid: art1 },
    { name: 'Jhayco', mbid: art2 },
  ]);
  assert.deepEqual(normalized.userTags, ['reggaeton', 'urbano latino']);
});

test('listenbrainz: bulk recording, artist, and release-group GET metadata with isGenre provenance, deezerArtistId parsing, chunking, and caching', () => {
  const rec1 = 'aaaaaaaa-1111-4111-8111-000000000001';
  const rec2 = 'aaaaaaaa-1111-4111-8111-000000000002';
  const art1 = 'bbbbbbbb-2222-4222-8222-000000000001';
  const art2 = 'bbbbbbbb-2222-4222-8222-000000000002';
  const rg1 = 'cccccccc-3333-4333-8333-000000000001';

  const { ctx, requests, cache } = createMockCtx((url) => {
    const u = new URL(url);
    if (u.pathname === '/1/metadata/recording/') {
      assert.equal(u.searchParams.get('inc'), 'artist tag release');
      return {
        status: 200,
        body: JSON.stringify({
          [rec1]: {
            recording: { name: 'unravel', length: 238000 },
            release: {
              name: 'Fantastic Magic',
              mbid: 'dddddddd-4444-4444-8444-000000000001',
              release_group_mbid: rg1,
              year: 2014,
              caa_id: 99911,
              caa_release_mbid: 'dddddddd-4444-4444-8444-000000000001',
            },
            artist: {
              name: 'TK from 凛として時雨',
              artists: [
                {
                  artist_mbid: art1,
                  name: 'TK from 凛として時雨',
                  area: 'Japan',
                  type: 'Person',
                  rels: { 'free streaming': 'https://www.deezer.com/artist/6412345' },
                },
              ],
            },
            tag: {
              recording: [
                { tag: 'j-rock', count: 12, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000001' },
                { tag: 'anime opening', count: 5 },
              ],
              release_group: [
                { tag: 'post-hardcore', count: 8, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000002' },
              ],
              artist: [
                { tag: 'math rock', count: 10, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000003' },
              ],
            },
          },
        }),
      };
    }

    if (u.pathname === '/1/metadata/artist/') {
      assert.equal(u.searchParams.get('inc'), 'tag');
      return {
        status: 200,
        body: JSON.stringify([
          {
            artist_mbid: art1,
            name: 'TK from 凛として時雨',
            area: 'Japan',
            type: 'Person',
            begin_year: 1982,
            rels: [{ url: 'https://www.deezer.com/en/artist/6412345' }],
            tag: {
              artist: [
                { tag: 'j-rock', count: 20, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000001' },
                { tag: 'seen live', count: 3 },
              ],
            },
          },
          {
            artist_mbid: art2,
            name: 'Bad Bunny',
            area: 'Puerto Rico',
            type: 'Person',
            begin_year: 1994,
            rels: { streaming: 'https://www.deezer.com/artist/10583405' },
            tag: {
              artist: [
                { tag: 'reggaeton', count: 40, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000010' },
                { tag: 'trap latino', count: 30, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000011' },
                { tag: 'puerto rican', count: 10 },
              ],
            },
          },
        ]),
      };
    }

    if (u.pathname === '/1/metadata/release_group/') {
      assert.equal(u.searchParams.get('inc'), 'artist tag release');
      return {
        status: 200,
        body: JSON.stringify({
          [rg1]: {
            release_group: { name: 'Un Verano Sin Ti', date: '2022-05-06', type: 'Album' },
            artist: {
              artists: [
                {
                  artist_mbid: art2,
                  name: 'Bad Bunny',
                  area: 'Puerto Rico',
                  type: 'Person',
                  rels: { 'free streaming': 'https://www.deezer.com/artist/10583405' },
                },
              ],
            },
            tag: {
              release_group: [
                { tag: 'reggaeton', count: 25, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000010' },
                { tag: 'summer', count: 4 },
              ],
              artist: [{ tag: 'latin trap', count: 15, genre_mbid: '11111111-aaaa-4aaa-8aaa-000000000011' }],
            },
          },
        }),
      };
    }

    return { status: 404, body: '' };
  });

  // 1. Recording bulk metadata (also filters out invalid UUIDs cleanly)
  const recMap = lb.fetchRecordingMetadataBulk(ctx, [rec1, rec2, 'not-a-uuid']);
  assert.ok(recMap[rec1]);
  assert.equal(recMap[rec2], undefined, 'Missing MBID omitted from result');
  assert.equal(recMap[rec1].releaseYear, 2014);
  assert.equal(recMap[rec1].lengthMs, 238000);
  assert.equal(recMap[rec1].artists[0].area, 'Japan');
  assert.equal(recMap[rec1].artists[0].type, 'Person');
  assert.equal(recMap[rec1].artists[0].deezerArtistId, '6412345');
  assert.equal(recMap[rec1].recordingTags[0].isGenre, true);
  assert.equal(recMap[rec1].recordingTags[1].isGenre, false);
  assert.equal(recMap[rec1].releaseGroupTags[0].name, 'post-hardcore');
  assert.equal(recMap[rec1].artistTags[0].name, 'math rock');
  assert.ok(cache.has('lb:v2:meta:rec:' + rec1));

  // Second call hits cache with zero extra requests
  const reqsAfterRec = requests.length;
  const recMapCached = lb.fetchRecordingMetadataBulk(ctx, [rec1, rec2]);
  assert.equal(requests.length, reqsAfterRec);
  assert.equal(recMapCached[rec1].releaseYear, 2014);

  // 2. Artist bulk metadata (chunkSize=1 tests multi-chunking)
  const artMap = lb.fetchArtistMetadataBulk(ctx, [art1, art2], { chunkSize: 1 });
  assert.equal(artMap[art1].deezerArtistId, '6412345');
  assert.equal(artMap[art1].type, 'Person');
  assert.equal(artMap[art1].beginYear, 1982);
  assert.deepEqual(artMap[art1].genres.map((g) => g.name), ['j-rock']);
  assert.deepEqual(artMap[art1].tags.map((t) => t.name), ['seen live']);
  assert.equal(artMap[art2].deezerArtistId, '10583405');
  assert.equal(artMap[art2].area, 'Puerto Rico');
  assert.equal(artMap[art2].genres.length, 2);
  assert.equal(artMap[art2].allTags.length, 3);

  // 3. Release-group bulk metadata
  const rgMap = lb.fetchReleaseGroupMetadataBulk(ctx, [rg1]);
  assert.ok(rgMap[rg1]);
  assert.equal(rgMap[rg1].name, 'Un Verano Sin Ti');
  assert.equal(rgMap[rg1].releaseYear, 2022);
  assert.equal(rgMap[rg1].type, 'Album');
  assert.deepEqual(rgMap[rg1].genres.map((g) => g.name), ['reggaeton']);
  assert.deepEqual(rgMap[rg1].tags.map((t) => t.name), ['summer']);
  assert.equal(rgMap[rg1].artists[0].deezerArtistId, '10583405');
});

test('musicbrainz: separates official genres vs userTags, preserves Unicode scripts, prevents search cache from poisoning MBID cache, and rejects loose homonyms', () => {
  const artistMbid = '55555555-6666-4777-8888-999999999999';

  // Unicode comparison must preserve CJK / Hangul / Cyrillic and strip Latin diacritics
  assert.equal(mb.normalizeForCompare('TK from 凛として時雨'), 'tk from 凛として時雨');
  assert.equal(mb.normalizeForCompare('봄날'), '봄날');
  assert.equal(mb.normalizeForCompare('Reggaetón'), 'reggaeton');

  const { ctx, requests, cache } = createMockCtx((url) => {
    if (url.includes('/ws/2/artist?query=')) {
      if (url.includes('Mora')) {
        return {
          status: 200,
          body: JSON.stringify({
            artists: [
              // Partial-name homonym mismatch "Morat" must be rejected when querying "Mora"
              { id: '11111111-1111-4111-8111-111111111111', name: 'Morat', score: 100, tags: [{ name: 'latin pop', count: 5 }] },
            ],
          }),
        };
      }
      // Search response omits official `genres` (real MusicBrainz search behavior)
      return {
        status: 200,
        body: JSON.stringify({
          artists: [
            {
              id: artistMbid,
              name: 'El Cuarteto de Nos',
              type: 'Group',
              country: 'UY',
              area: { name: 'Uruguay', 'iso-3166-1-codes': ['UY'] },
              'life-span': { begin: '1984', ended: false },
              score: 100,
              tags: [{ name: 'seen live', count: 2 }],
            },
          ],
        }),
      };
    }

    if (url.includes('/ws/2/artist/' + artistMbid)) {
      return {
        status: 200,
        body: JSON.stringify({
          id: artistMbid,
          name: 'El Cuarteto de Nos',
          type: 'Group',
          country: 'UY',
          area: { name: 'Uruguay', 'iso-3166-1-codes': ['UY'] },
          'life-span': { begin: '1984', ended: false },
          genres: [
            { name: 'alternative rock', count: 14 },
            { name: 'rock en español', count: 10 },
          ],
          tags: [
            { name: 'seen live', count: 4 },
            { name: 'alternative rock', count: 14 },
          ],
        }),
      };
    }

    return { status: 404, body: '{}' };
  });

  const budget = mb.createRequestBudget({ maxRequests: 10, minIntervalMs: 0 });

  // 1. Homonym mismatch rejected under tightened 0.72 threshold
  const badMatch = mb.getArtistMetadata(ctx, { name: 'Mora' }, { budget });
  assert.equal(badMatch, null, 'Must reject "Morat" when searching for "Mora"');

  // 2. Name search succeeds with fromSearch=true and MUST NOT poison mb:v2:artist:mbid:<id>
  const searchHit = mb.getArtistMetadata(ctx, { name: 'El Cuarteto de Nos' }, { budget });
  assert.ok(searchHit);
  assert.equal(searchHit.fromSearch, true);
  assert.equal(searchHit.type, 'Group');
  assert.equal(searchHit.country, 'UY');
  assert.equal(searchHit.area, 'Uruguay');
  assert.equal(searchHit.genres.length, 0);
  assert.equal(cache.has('mb:v2:artist:mbid:' + artistMbid), false, 'Search hit must NEVER poison MBID cache');

  // 3. Subsequent MBID lookup fetches full ?inc=tags+genres and preserves genres vs userTags
  const fullHit = mb.getArtistMetadata(ctx, { mbid: artistMbid, name: 'El Cuarteto de Nos' }, { budget });
  assert.ok(fullHit);
  assert.equal(fullHit.fromSearch, false);
  assert.deepEqual(fullHit.genres.map((g) => g.name), ['alternative rock', 'rock en español']);
  assert.equal(fullHit.genres.every((g) => g.isGenre === true), true);
  assert.deepEqual(fullHit.userTags.map((t) => t.name), ['seen live']);
  assert.equal(fullHit.userTags.every((t) => t.isGenre === false), true);
  assert.ok(fullHit.tags.some((t) => t.name === 'alternative rock' && t.isGenre === true));
  assert.ok(requests.some((r) => r.url.includes('/ws/2/artist/' + artistMbid + '?inc=tags+genres')));
});

test('deezer: Unicode CJK/Hangul normalization, extractPrimaryArtist, bpm/gain/genreId/fans, getGenreMap, getArtistRelated, getAlbumById consistency, artistId pass-through, and homonym guard', () => {
  // 1. Unicode normalization preserves Japanese/Korean while stripping Latin diacritics
  assert.equal(dz.normalizeText('凛として時雨'), '凛として時雨');
  assert.equal(dz.normalizeText('봄날 (Spring Day)'), '봄날 spring day');
  assert.equal(dz.normalizeText('Reggaetón Latino'), 'reggaeton latino');
  assert.ok(
    dz.scoreTrackMatch(
      { title: '봄날', artist: 'BTS' },
      { title: '봄날', artistName: 'BTS', albumTitle: 'You Never Walk Alone' }
    ) >= 0.95
  );
  assert.ok(
    dz.scoreTrackMatch(
      { title: '봄날', artist: 'BTS' },
      { title: 'Dynamite', artistName: 'BTS', albumTitle: 'BE' }
    ) < 0.3,
    'Different Korean/Latin titles must NOT falsely match as empty strings'
  );

  // 2. extractPrimaryArtist handles collabs without breaking canonical bands
  assert.equal(dz.extractPrimaryArtist('Bad Bunny, Jhayco'), 'Bad Bunny');
  assert.equal(dz.extractPrimaryArtist('Rauw Alejandro x Bizarrap'), 'Rauw Alejandro');
  assert.equal(dz.extractPrimaryArtist('Bizarrap & Quevedo'), 'Bizarrap');
  assert.equal(dz.extractPrimaryArtist('Feid (feat. Yandel)'), 'Feid');
  assert.equal(dz.extractPrimaryArtist('Simon & Garfunkel'), 'Simon & Garfunkel');
  assert.equal(dz.extractPrimaryArtist('El Cuarteto de Nos'), 'El Cuarteto de Nos');
  assert.equal(dz.extractPrimaryArtist('Bob Marley & The Wailers'), 'Bob Marley & The Wailers');
  assert.equal(dz.extractPrimaryArtist('Tyler, The Creator'), 'Tyler, The Creator');

  const { ctx, requests } = createMockCtx((url) => {
    if (url.endsWith('/genre')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [
            { id: 0, name: 'All' },
            { id: 197, name: 'Latin Music' },
            { id: 122, name: 'Reggaeton' },
            { id: 152, name: 'Rock' },
          ],
        }),
      };
    }
    if (url.endsWith('/track/3001')) {
      return {
        status: 200,
        body: JSON.stringify({
          id: 3001,
          title: 'Tití Me Preguntó',
          artist: { id: 10583405, name: 'Bad Bunny' },
          album: { id: 4001, title: 'Un Verano Sin Ti', release_date: '2022-05-06' },
          duration: 243,
          isrc: 'QM6MZ2214877',
          bpm: 106.7,
          gain: -7.4,
        }),
      };
    }
    if (url.endsWith('/album/4001')) {
      return {
        status: 200,
        body: JSON.stringify({
          id: 4001,
          title: 'Un Verano Sin Ti',
          artist: { id: 10583405, name: 'Bad Bunny' },
          release_date: '2022-05-06',
          genre_id: 122,
          fans: 980000,
          genres: { data: [{ id: 122, name: 'Reggaeton' }] },
          record_type: 'album',
        }),
      };
    }
    if (url.includes('/artist/10583405/related')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [
            { id: 5001, name: 'Feid', nb_fan: 4500000, nb_album: 12 },
            { id: 5002, name: 'Rauw Alejandro', nb_fan: 6000000, nb_album: 10 },
          ],
        }),
      };
    }
    if (url.includes('/artist/10583405/top')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [{ id: 3001, title: 'Tití Me Preguntó', artist: { id: 10583405, name: 'Bad Bunny' }, duration: 243 }],
        }),
      };
    }
    if (url.includes('/artist/10583405/albums')) {
      return {
        status: 200,
        body: JSON.stringify({
          data: [{ id: 4001, title: 'Un Verano Sin Ti', release_date: '2022-05-06', genre_id: 122, fans: 980000, record_type: 'album' }],
        }),
      };
    }
    if (url.includes('/search/artist?')) {
      const q = new URL(url).searchParams.get('q') || '';
      if (q === 'TK') {
        return {
          status: 200,
          body: JSON.stringify({
            data: [{ id: 777, name: 'TK from Ling Tosite Sigure', nb_fan: 300000 }],
          }),
        };
      }
      if (q === 'Bad Bunny') {
        return {
          status: 200,
          body: JSON.stringify({
            data: [{ id: 10583405, name: 'Bad Bunny', nb_fan: 20000000 }],
          }),
        };
      }
      return { status: 200, body: JSON.stringify({ data: [] }) };
    }
    return { status: 404, body: '' };
  });

  // 3. getGenreMap
  const genres = dz.getGenreMap(ctx);
  assert.equal(genres['122'], 'Reggaeton');
  assert.equal(genres['197'], 'Latin Music');
  assert.equal(genres['0'], undefined, 'Genre ID 0 ("All") should be excluded');

  // 4. bpm & gain on getTrackById
  const track = dz.getTrackById(ctx, '3001');
  assert.equal(track.bpm, 106.7);
  assert.equal(track.gain, -7.4);

  // 5. getAlbumById consistent return type on BOTH miss and hit + genreId & fans
  const albMiss = dz.getAlbumById(ctx, '4001');
  const albHit = dz.getAlbumById(ctx, '4001');
  assert.equal(albMiss.albumId, '4001');
  assert.equal(albMiss.genreId, '122');
  assert.equal(albMiss.fans, 980000);
  assert.deepEqual(albHit, albMiss, 'getAlbumById must return identical normalized shape on cache hit and miss');

  // 6. Exact deezerArtistId pass-through bypasses /search/artist completely
  const searchReqsBefore = requests.filter((r) => r.url.includes('/search/artist')).length;
  const related = dz.getArtistRelated(ctx, 'Bad Bunny', 10, { deezerArtistId: '10583405' });
  const topTracks = dz.getArtistTopTracks(ctx, 'Bad Bunny', 5, { artistId: '10583405' });
  const albums = dz.getArtistAlbums(ctx, 'Bad Bunny', 5, { deezerArtistId: '10583405' });
  const searchReqsAfter = requests.filter((r) => r.url.includes('/search/artist')).length;

  assert.equal(searchReqsAfter, searchReqsBefore, 'Exact artistId/deezerArtistId pass-through must NOT call /search/artist');
  assert.equal(related.length, 2);
  assert.equal(related[0].name, 'Feid');
  assert.equal(topTracks.length, 1);
  assert.equal(albums.length, 1);
  assert.equal(albums[0].genreId, '122');
  assert.equal(albums[0].fans, 980000);

  // 7. Strict 0.70 threshold rejects loose homonyms & collab fallback resolves primary artist
  assert.equal(dz.searchArtist(ctx, 'TK'), null, '"TK" must not loosely match "TK from Ling Tosite Sigure"');
  const collabHit = dz.searchArtist(ctx, 'Bad Bunny, Jhayco');
  assert.ok(collabHit);
  assert.equal(collabHit.artistId, '10583405');
});

test('listenbrainz: bulk recording and release-group metadata fall through JSON null year/date fields', () => {
  const recMbid = 'eeeeeeee-1111-4111-8111-000000000001';
  const rgMbid1 = 'ffffffff-2222-4222-8222-000000000001';
  const rgMbid2 = 'ffffffff-2222-4222-8222-000000000002';

  const { ctx } = createMockCtx((url) => {
    const u = new URL(url);
    if (u.pathname === '/1/metadata/recording/') {
      return {
        status: 200,
        body: JSON.stringify({
          [recMbid]: {
            recording: { name: 'Null Year Fallback Track', length: 200000 },
            release: { name: 'Album With Null Year', year: null, date: '2021-07-15' },
            artist: { artists: [] },
            tag: { recording: [], release_group: [], artist: [] },
          },
        }),
      };
    }
    if (u.pathname === '/1/metadata/release_group/') {
      return {
        status: 200,
        body: JSON.stringify({
          [rgMbid1]: {
            release_group: { name: 'Null RG Date', date: null, year: null, type: 'Album' },
            release: { name: 'Null RG Date', date: '2019-03-22', year: null },
            artist: { artists: [] },
            tag: { release_group: [], artist: [] },
          },
          [rgMbid2]: {
            release_group: { name: 'Null RG Date And Rel Date', date: null, year: null, type: 'Album' },
            release: { name: 'Null RG Date And Rel Date', date: null, year: 2023 },
            artist: { artists: [] },
            tag: { release_group: [], artist: [] },
          },
        }),
      };
    }
    return { status: 404, body: '' };
  });

  const recRes = lb.fetchRecordingMetadataBulk(ctx, [recMbid]);
  assert.equal(recRes[recMbid].releaseYear, 2021, 'null rel.year must fall back to rel.date');

  const rgRes = lb.fetchReleaseGroupMetadataBulk(ctx, [rgMbid1, rgMbid2]);
  assert.equal(rgRes[rgMbid1].releaseYear, 2019, 'null rg.date/rg.year must fall back to rel.date');
  assert.equal(rgRes[rgMbid2].releaseYear, 2023, 'null rg.date/rg.year/rel.date must fall back to rel.year');
});


