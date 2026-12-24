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

test('listenbrainz: Labs similar-artists batching and 4xx per-MBID fallback', () => {
  const seedA = 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa';
  const seedB = 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb';
  const sim1 = 'cccccccc-cccc-cccc-cccc-cccccccccccc';
  const sim2 = 'dddddddd-dddd-dddd-dddd-dddddddddddd';

  // Batch success case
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
  const batchRes = lb.fetchSimilarArtists(batchMock.ctx, [seedA, seedB]);
  assert.equal(batchMock.requests.length, 1);
  assert.equal(batchRes.length, 2, 'Seed artist must be excluded by default');
  assert.equal(batchRes[0].artistMbid, sim1);
  assert.equal(batchRes[0].score, 1);
  assert.deepEqual(batchRes[0].referenceMbids.sort(), [seedA, seedB].sort());

  // 400 on batch -> graceful fallback to per-MBID GET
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
  const fbRes = lb.fetchSimilarArtists(fallbackMock.ctx, [seedA, seedB]);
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
