'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const zlib = require('node:zlib');

const ROOT_DIR = path.resolve(__dirname, '..');
const MANIFEST_PATH = path.join(ROOT_DIR, 'manifest.json');
const SRC_INDEX_PATH = path.join(ROOT_DIR, 'src', 'index.js');
const DIST_INDEX_PATH = path.join(ROOT_DIR, 'dist', 'index.js');
const DIST_SFLX_PATH = path.join(ROOT_DIR, 'dist', 'mornye-ml-mixes.sflx');

const TEST_USER = 'ItsZekken';

// ============================================================================
// Rich Offline Mock Catalog & Network Router (Zero Real Network Calls)
// ============================================================================

const ARTISTS = [
  // Cluster 1: Shoegaze / Dream Pop (morning)
  {
    name: 'Slowdive',
    mbid: '10000001-0000-4000-8000-000000000001',
    dzId: 101,
    tags: ['shoegaze', 'dream pop', 'ethereal'],
    year: 1993,
    album: { title: 'Souvlaki', rgMbid: '20000001-0000-4000-8000-000000000001', dzId: 1001, year: '1993-05-17', genre: 'Shoegaze' },
    tracks: [
      { id: 10001, title: 'Alison', dur: 231, isrc: 'GBBBN9300101' },
      { id: 10002, title: 'Machine Gun', dur: 268, isrc: 'GBBBN9300102' },
      { id: 10003, title: '40 Days', dur: 196, isrc: 'GBBBN9300103' },
      { id: 10004, title: 'When the Sun Hits', dur: 287, isrc: 'GBBBN9300104' },
      { id: 10005, title: 'Souvlaki Space Station', dur: 358, isrc: 'GBBBN9300105' },
    ],
  },
  {
    name: 'My Bloody Valentine',
    mbid: '10000002-0000-4000-8000-000000000002',
    dzId: 102,
    tags: ['shoegaze', 'noise pop', 'dream pop'],
    year: 1991,
    album: { title: 'Loveless', rgMbid: '20000002-0000-4000-8000-000000000002', dzId: 1002, year: '1991-11-04', genre: 'Shoegaze' },
    tracks: [
      { id: 10011, title: 'Only Shallow', dur: 257, isrc: 'GBBBN9100201' },
      { id: 10012, title: 'When You Sleep', dur: 251, isrc: 'GBBBN9100202' },
      { id: 10013, title: 'Sometimes', dur: 319, isrc: 'GBBBN9100203' },
      { id: 10014, title: 'Soon', dur: 418, isrc: 'GBBBN9100204' },
    ],
  },
  // Cluster 2: Art Rock / Alternative (afternoon)
  {
    name: 'Radiohead',
    mbid: '10000003-0000-4000-8000-000000000003',
    dzId: 103,
    tags: ['art rock', 'alternative rock', 'experimental rock'],
    year: 2007,
    album: { title: 'In Rainbows', rgMbid: '20000003-0000-4000-8000-000000000003', dzId: 1003, year: '2007-10-10', genre: 'Alternative' },
    tracks: [
      { id: 10021, title: '15 Step', dur: 237, isrc: 'GBAYE0700301' },
      { id: 10022, title: 'Bodysnatchers', dur: 242, isrc: 'GBAYE0700302' },
      { id: 10023, title: 'Nude', dur: 255, isrc: 'GBAYE0700303' },
      { id: 10024, title: 'Weird Fishes', dur: 318, isrc: 'GBAYE0700304' },
      { id: 10025, title: 'Reckoner', dur: 290, isrc: 'GBAYE0700305' },
    ],
  },
  {
    name: 'Thom Yorke',
    mbid: '10000004-0000-4000-8000-000000000004',
    dzId: 104,
    tags: ['art rock', 'alternative rock', 'glitch'],
    year: 2006,
    album: { title: 'The Eraser', rgMbid: '20000004-0000-4000-8000-000000000004', dzId: 1004, year: '2006-07-10', genre: 'Alternative' },
    tracks: [
      { id: 10031, title: 'The Eraser', dur: 295, isrc: 'GBBKS0600401' },
      { id: 10032, title: 'Analyse', dur: 242, isrc: 'GBBKS0600402' },
      { id: 10033, title: 'Black Swan', dur: 289, isrc: 'GBBKS0600403' },
      { id: 10034, title: 'Harrowdown Hill', dur: 278, isrc: 'GBBKS0600404' },
    ],
  },
  // Cluster 3: Jazz / Bebop (evening)
  {
    name: 'Miles Davis',
    mbid: '10000005-0000-4000-8000-000000000005',
    dzId: 105,
    tags: ['jazz', 'modal jazz', 'cool jazz'],
    year: 1959,
    album: { title: 'Kind of Blue', rgMbid: '20000005-0000-4000-8000-000000000005', dzId: 1005, year: '1959-08-17', genre: 'Jazz' },
    tracks: [
      { id: 10041, title: 'So What', dur: 562, isrc: 'USSM15900501' },
      { id: 10042, title: 'Freddie Freeloader', dur: 586, isrc: 'USSM15900502' },
      { id: 10043, title: 'Blue in Green', dur: 337, isrc: 'USSM15900503' },
      { id: 10044, title: 'All Blues', dur: 693, isrc: 'USSM15900504' },
    ],
  },
  {
    name: 'Bill Evans',
    mbid: '10000006-0000-4000-8000-000000000006',
    dzId: 106,
    tags: ['jazz', 'piano jazz', 'cool jazz'],
    year: 1961,
    album: { title: 'Waltz for Debby', rgMbid: '20000006-0000-4000-8000-000000000006', dzId: 1006, year: '1961-06-25', genre: 'Jazz' },
    tracks: [
      { id: 10051, title: 'My Foolish Heart', dur: 296, isrc: 'USFI86100601' },
      { id: 10052, title: 'Waltz for Debby', dur: 418, isrc: 'USFI86100602' },
      { id: 10053, title: 'Detour Ahead', dur: 455, isrc: 'USFI86100603' },
      { id: 10054, title: 'Milestones', dur: 397, isrc: 'USFI86100604' },
    ],
  },
  // Cluster 4: Electronic / IDM (late_night)
  {
    name: 'Boards of Canada',
    mbid: '10000007-0000-4000-8000-000000000007',
    dzId: 107,
    tags: ['idm', 'ambient techno', 'downtempo'],
    year: 1998,
    album: { title: 'Music Has the Right to Children', rgMbid: '20000007-0000-4000-8000-000000000007', dzId: 1007, year: '1998-04-20', genre: 'Electronic' },
    tracks: [
      { id: 10061, title: 'Roygbiv', dur: 151, isrc: 'GBBPW9800701' },
      { id: 10062, title: 'Turquoise Hexagon Sun', dur: 309, isrc: 'GBBPW9800702' },
      { id: 10063, title: 'Aquarius', dur: 358, isrc: 'GBBPW9800703' },
      { id: 10064, title: 'Olson', dur: 91, isrc: 'GBBPW9800704' },
    ],
  },
  {
    name: 'Aphex Twin',
    mbid: '10000008-0000-4000-8000-000000000008',
    dzId: 108,
    tags: ['idm', 'ambient techno', 'braindance'],
    year: 1992,
    album: { title: 'Selected Ambient Works 85-92', rgMbid: '20000008-0000-4000-8000-000000000008', dzId: 1008, year: '1992-11-09', genre: 'Electronic' },
    tracks: [
      { id: 10071, title: 'Xtal', dur: 294, isrc: 'BEK019200801' },
      { id: 10072, title: 'Tha', dur: 546, isrc: 'BEK019200802' },
      { id: 10073, title: 'Pulsewidth', dur: 226, isrc: 'BEK019200803' },
      { id: 10074, title: 'Heliosphan', dur: 291, isrc: 'BEK019200804' },
    ],
  },
];

// Discovery artists (not in user's listens, returned via Labs similar-artists & CF recs)
const DISCOVERY_ARTISTS = [
  {
    name: 'Lush',
    mbid: '10000009-0000-4000-8000-000000000009',
    dzId: 109,
    simTo: '10000001-0000-4000-8000-000000000001',
    tags: ['shoegaze', 'dream pop'],
    year: 1992,
    album: { title: 'Spooky', rgMbid: '20000009-0000-4000-8000-000000000009', dzId: 1009, year: '1992-01-27', genre: 'Shoegaze' },
    tracks: [
      { id: 10081, title: 'For Love', dur: 210, isrc: 'GBCAD9200901' },
      { id: 10082, title: 'Superblast', dur: 247, isrc: 'GBCAD9200902' },
      { id: 10083, title: 'Nothing Natural', dur: 354, isrc: 'GBCAD9200903' },
    ],
  },
  {
    name: 'Portishead',
    mbid: '10000010-0000-4000-8000-000000000010',
    dzId: 110,
    simTo: '10000003-0000-4000-8000-000000000003',
    tags: ['art rock', 'trip-hop', 'alternative rock'],
    year: 1994,
    album: { title: 'Dummy', rgMbid: '20000010-0000-4000-8000-000000000010', dzId: 1010, year: '1994-08-22', genre: 'Alternative' },
    tracks: [
      { id: 10091, title: 'Mysterons', dur: 302, isrc: 'GBF089401001' },
      { id: 10092, title: 'Sour Times', dur: 251, isrc: 'GBF089401002' },
      { id: 10093, title: 'Glory Box', dur: 306, isrc: 'GBF089401003' },
    ],
  },
  {
    name: 'John Coltrane',
    mbid: '10000011-0000-4000-8000-000000000011',
    dzId: 111,
    simTo: '10000005-0000-4000-8000-000000000005',
    tags: ['jazz', 'modal jazz', 'hard bop'],
    year: 1965,
    album: { title: 'A Love Supreme', rgMbid: '20000011-0000-4000-8000-000000000011', dzId: 1011, year: '1965-01-01', genre: 'Jazz' },
    tracks: [
      { id: 10101, title: 'Acknowledgement', dur: 463, isrc: 'USGR16501101' },
      { id: 10102, title: 'Resolution', dur: 440, isrc: 'USGR16501102' },
      { id: 10103, title: 'Pursuance', dur: 642, isrc: 'USGR16501103' },
    ],
  },
  {
    name: 'Autechre',
    mbid: '10000012-0000-4000-8000-000000000012',
    dzId: 112,
    simTo: '10000007-0000-4000-8000-000000000007',
    tags: ['idm', 'ambient techno', 'glitch'],
    year: 1995,
    album: { title: 'Tri Repetae', rgMbid: '20000012-0000-4000-8000-000000000012', dzId: 1012, year: '1995-11-06', genre: 'Electronic' },
    tracks: [
      { id: 10111, title: 'Dael', dur: 399, isrc: 'GBBPW9501201' },
      { id: 10112, title: 'Clipper', dur: 513, isrc: 'GBBPW9501202' },
      { id: 10113, title: 'Eutow', dur: 256, isrc: 'GBBPW9501203' },
    ],
  },
];

// External artists completely absent from user's listens & stats (for unseen-seed getRelatedTracks regression tests)
const EXTERNAL_UNSEEN_ARTISTS = [
  {
    name: 'Queen',
    mbid: '10000013-0000-4000-8000-000000000013',
    dzId: 113,
    tags: ['classic rock', 'glam rock', 'arena rock'],
    year: 1975,
    album: { title: 'A Night at the Opera', rgMbid: '20000013-0000-4000-8000-000000000013', dzId: 1013, year: '1975-11-21', genre: 'Rock' },
    tracks: [
      { id: 10121, title: 'Bohemian Rhapsody', dur: 354, isrc: 'GBUM71029604' },
      { id: 10122, title: 'Love of My Life', dur: 217, isrc: 'GBUM71029605' },
      { id: 10123, title: 'Youre My Best Friend', dur: 172, isrc: 'GBUM71029606' },
      { id: 10124, title: '39', dur: 211, isrc: 'GBUM71029607' },
    ],
  },
  {
    name: 'David Bowie',
    mbid: '10000014-0000-4000-8000-000000000014',
    dzId: 114,
    simTo: '10000013-0000-4000-8000-000000000013',
    tags: ['glam rock', 'classic rock', 'art rock'],
    year: 1972,
    album: { title: 'The Rise and Fall of Ziggy Stardust', rgMbid: '20000014-0000-4000-8000-000000000014', dzId: 1014, year: '1972-06-16', genre: 'Rock' },
    tracks: [
      { id: 10131, title: 'Starman', dur: 254, isrc: 'USJT11200001' },
      { id: 10132, title: 'Moonage Daydream', dur: 279, isrc: 'USJT11200002' },
      { id: 10133, title: 'Ziggy Stardust', dur: 193, isrc: 'USJT11200003' },
      { id: 10134, title: 'Suffragette City', dur: 205, isrc: 'USJT11200004' },
    ],
  },
];

const ALL_CATALOG_ARTISTS = ARTISTS.concat(DISCOVERY_ARTISTS, EXTERNAL_UNSEEN_ARTISTS);

function buildSyntheticListens(nowSec, opts) {
  const cfgOpts = opts || {};
  const listens = [];
  const day = 86400;

  function makeMeta(artist, trk) {
    const meta = {
      track_name: trk.title,
      artist_name: artist.name,
      release_name: artist.album.title,
    };
    if (!cfgOpts.noMbids) {
      meta.mbid_mapping = {
        recording_mbid: `30000001-0000-4000-8000-${String(trk.id).padStart(12, '0')}`,
        artist_mbids: [artist.mbid],
        release_group_mbid: artist.album.rgMbid,
      };
    }
    return meta;
  }

  // Build listens across 4 circadian windows (using UTC timestamps aligned to UTC-5 local time)
  // Morning (09:00 local = 14:00 UTC): Shoegaze (Slowdive + MBV, including a full-album run of Souvlaki)
  const baseDayStart = cfgOpts.allRecent
    ? nowSec - 7200
    : Math.floor(nowSec / day) * day - 10 * day;

  // 1. Full-album run of Slowdive - Souvlaki (5 consecutive distinct tracks)
  for (let i = 0; i < ARTISTS[0].tracks.length; i++) {
    const trk = ARTISTS[0].tracks[i];
    listens.push({
      listened_at: cfgOpts.allRecent ? baseDayStart + i * 240 : baseDayStart + 14 * 3600 + i * 240,
      track_metadata: makeMeta(ARTISTS[0], trk),
    });
  }

  // Repeat sessions across the last 25 days to produce rich co-occurrence PPMI & circadian profiles
  const pairConfigs = [
    { a: ARTISTS[0], b: ARTISTS[1], utcHour: 14 }, // 09:00 local (morning)
    { a: ARTISTS[2], b: ARTISTS[3], utcHour: 20 }, // 15:00 local (afternoon)
    { a: ARTISTS[4], b: ARTISTS[5], utcHour: 1 },  // 20:00 local (evening)
    { a: ARTISTS[6], b: ARTISTS[7], utcHour: 7 },  // 02:00 local (late_night)
  ];

  for (let d = 1; d <= 5; d++) {
    for (let p = 0; p < pairConfigs.length; p++) {
      const cfg = pairConfigs[p];
      const sessionStart = cfgOpts.allRecent
        ? nowSec - 3600 - (d * 10 + p) * 60
        : Math.floor(nowSec / day) * day - d * 3 * day + cfg.utcHour * 3600;
      const trkA = cfg.a.tracks[d % cfg.a.tracks.length];
      const trkB = cfg.b.tracks[d % cfg.b.tracks.length];
      listens.push({
        listened_at: sessionStart,
        track_metadata: makeMeta(cfg.a, trkA),
      });
      listens.push({
        listened_at: sessionStart + 300,
        track_metadata: makeMeta(cfg.b, trkB),
      });
    }
  }

  // Sort descending by listened_at (exact ListenBrainz API convention)
  listens.sort((a, b) => b.listened_at - a.listened_at);
  return listens;
}

function createMockNetworkHandler(options) {
  const opts = options || {};
  const nowSec = opts.nowSec || Math.floor(Date.UTC(2026, 11, 24, 15, 0, 0) / 1000);
  const listens = opts.emptyListens
    ? []
    : buildSyntheticListens(nowSec, { noMbids: opts.noMbids, allRecent: opts.allRecent });

  const artistByMbid = new Map();
  const albumByRgMbid = new Map();
  const trackByDzId = new Map();
  const albumByDzId = new Map();
  const artistByDzId = new Map();

  for (const a of ALL_CATALOG_ARTISTS) {
    artistByMbid.set(a.mbid, a);
    albumByRgMbid.set(a.album.rgMbid, a);
    albumByDzId.set(String(a.album.dzId), a);
    artistByDzId.set(String(a.dzId), a);
    for (const t of a.tracks) {
      trackByDzId.set(String(t.id), { artist: a, track: t });
    }
  }

  function dzTrackJson(a, t, pos) {
    const cover = `https://cdn-images.dzcdn.net/images/cover/${a.album.dzId}/1000x1000.jpg`;
    return {
      id: t.id,
      title: t.title,
      title_short: t.title,
      duration: t.dur,
      isrc: t.isrc,
      track_position: pos || 1,
      disk_number: 1,
      rank: 500000,
      explicit_lyrics: false,
      preview: `https://cdns-preview.dzcdn.net/stream/${t.id}.mp3`,
      link: `https://www.deezer.com/track/${t.id}`,
      artist: { id: a.dzId, name: a.name },
      album: {
        id: a.album.dzId,
        title: a.album.title,
        release_date: a.album.year,
        cover_xl: cover,
        cover_big: cover,
        cover_medium: cover,
      },
    };
  }

  function dzAlbumJson(a) {
    const cover = `https://cdn-images.dzcdn.net/images/cover/${a.album.dzId}/1000x1000.jpg`;
    return {
      id: a.album.dzId,
      title: a.album.title,
      artist: { id: a.dzId, name: a.name },
      release_date: a.album.year,
      nb_tracks: a.tracks.length,
      duration: a.tracks.reduce((s, t) => s + t.dur, 0),
      record_type: 'album',
      genres: { data: [{ name: a.album.genre }] },
      label: 'Mock Records',
      cover_xl: cover,
      cover_big: cover,
      cover_medium: cover,
      tracks: { data: a.tracks.map((t, i) => dzTrackJson(a, t, i + 1)) },
    };
  }

  return function handleHttp(url) {
    const u = new URL(url);
    const host = u.hostname;
    const pathname = u.pathname;

    // 1. ListenBrainz API
    if (host === 'api.listenbrainz.org') {
      if (pathname.includes('/listen-count')) {
        if (pathname.includes('/unknown_user/')) {
          return { status: 404, body: '{"error":"User not found"}' };
        }
        return {
          status: 200,
          body: JSON.stringify({ payload: { count: listens.length } }),
        };
      }
      if (pathname.endsWith('/listens')) {
        const count = Number(u.searchParams.get('count') || 100);
        const maxTs = u.searchParams.get('max_ts') ? Number(u.searchParams.get('max_ts')) : Infinity;
        const slice = listens.filter((l) => l.listened_at < maxTs).slice(0, count);
        return {
          status: 200,
          body: JSON.stringify({ payload: { count: slice.length, listens: slice } }),
        };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/artists')) {
        if (opts.stats204 || opts.emptyListens) return { status: 204, body: '' };
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              artists: ARTISTS.map((a, idx) => ({
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: 50 - idx * 4,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/release-groups')) {
        if (opts.stats204 || opts.emptyListens) return { status: 204, body: '' };
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              release_groups: ARTISTS.map((a, idx) => ({
                release_group_name: a.album.title,
                release_group_mbid: a.album.rgMbid,
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: 30 - idx * 2,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/cf/recommendation/user/')) {
        if (opts.cf204 || opts.emptyListens) return { status: 204, body: '' };
        const recs = [];
        for (let i = 0; i < DISCOVERY_ARTISTS.length; i++) {
          const da = DISCOVERY_ARTISTS[i];
          for (let j = 0; j < da.tracks.length; j++) {
            const trk = da.tracks[j];
            recs.push({
              recording_mbid: `40000001-0000-4000-8000-${String(trk.id).padStart(12, '0')}`,
              recording_name: trk.title,
              artist_name: da.name,
              artist_mbids: [da.mbid],
              release_name: da.album.title,
              release_group_mbid: da.album.rgMbid,
              score: 0.95 - i * 0.08 - j * 0.02,
            });
          }
        }
        return { status: 200, body: JSON.stringify({ payload: { mbids: recs } }) };
      }
    }

    // 2. ListenBrainz Labs
    if (host === 'labs.api.listenbrainz.org') {
      if (opts.labsOutage) {
        return { status: 503, body: 'Service Unavailable' };
      }
      const seeds = u.searchParams.getAll('artist_mbids');
      const rows = [];
      for (const da of ALL_CATALOG_ARTISTS) {
        if (da.simTo && (seeds.length === 0 || seeds.includes(da.simTo))) {
          rows.push({
            artist_mbid: da.mbid,
            name: da.name,
            score: 85,
            reference_mbid: da.simTo,
          });
        }
      }
      return { status: 200, body: JSON.stringify(rows) };
    }

    // 3. MusicBrainz
    if (host === 'musicbrainz.org') {
      if (opts.mbOutage) {
        return { status: 503, body: 'MusicBrainz Unavailable' };
      }
      if (pathname === '/ws/2/artist') {
        const q = (u.searchParams.get('query') || '').toLowerCase();
        const matches = ALL_CATALOG_ARTISTS.filter((a) => q.includes(a.name.toLowerCase()));
        return {
          status: 200,
          body: JSON.stringify({
            artists: matches.map((a) => ({
              id: a.mbid,
              name: a.name,
              score: 100,
              'life-span': { begin: String(a.year) },
              genres: a.tags.map((t, i) => ({ name: t, count: 20 - i * 3 })),
              tags: [],
            })),
          }),
        };
      }
      const artistMatch = pathname.match(/^\/ws\/2\/artist\/([^/]+)$/);
      if (artistMatch) {
        const a = artistByMbid.get(artistMatch[1].toLowerCase());
        if (!a) return { status: 404, body: '{}' };
        return {
          status: 200,
          body: JSON.stringify({
            id: a.mbid,
            name: a.name,
            'life-span': { begin: String(a.year) },
            genres: a.tags.map((t, i) => ({ name: t, count: 20 - i * 3 })),
            tags: [],
          }),
        };
      }
      const rgMatch = pathname.match(/^\/ws\/2\/release-group\/([^/]+)$/);
      if (rgMatch) {
        const a = albumByRgMbid.get(rgMatch[1].toLowerCase());
        if (!a) return { status: 404, body: '{}' };
        return {
          status: 200,
          body: JSON.stringify({
            id: a.album.rgMbid,
            title: a.album.title,
            'primary-type': 'Album',
            'first-release-date': a.album.year,
            'artist-credit': [{ name: a.name, artist: { id: a.mbid, name: a.name } }],
            genres: a.tags.map((t, i) => ({ name: t, count: 15 - i * 2 })),
          }),
        };
      }
      return { status: 404, body: '{}' };
    }

    // 4. Deezer API
    if (host === 'api.deezer.com') {
      const trackMatch = pathname.match(/^\/track\/(\d+)$/);
      if (trackMatch) {
        const entry = trackByDzId.get(trackMatch[1]);
        if (!entry) return { status: 200, body: JSON.stringify({ error: { type: 'DataException', code: 800, message: 'no data' } }) };
        return { status: 200, body: JSON.stringify(dzTrackJson(entry.artist, entry.track, 1)) };
      }
      const albumMatch = pathname.match(/^\/album\/(\d+)$/);
      if (albumMatch) {
        const a = albumByDzId.get(albumMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ error: { type: 'DataException', code: 800, message: 'no data' } }) };
        return { status: 200, body: JSON.stringify(dzAlbumJson(a)) };
      }
      const albumTracksMatch = pathname.match(/^\/album\/(\d+)\/tracks$/);
      if (albumTracksMatch) {
        const a = albumByDzId.get(albumTracksMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [], total: 0 }) };
        return {
          status: 200,
          body: JSON.stringify({
            total: a.tracks.length,
            data: a.tracks.map((t, i) => dzTrackJson(a, t, i + 1)),
          }),
        };
      }
      const artistTopMatch = pathname.match(/^\/artist\/(\d+)\/top$/);
      if (artistTopMatch) {
        const a = artistByDzId.get(artistTopMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [] }) };
        return {
          status: 200,
          body: JSON.stringify({
            data: a.tracks.map((t, i) => dzTrackJson(a, t, i + 1)),
          }),
        };
      }
      const artistAlbumsMatch = pathname.match(/^\/artist\/(\d+)\/albums$/);
      if (artistAlbumsMatch) {
        const a = artistByDzId.get(artistAlbumsMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [] }) };
        return {
          status: 200,
          body: JSON.stringify({
            data: [dzAlbumJson(a)],
          }),
        };
      }
      if (pathname === '/search/artist') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const matches = ALL_CATALOG_ARTISTS.filter((a) => a.name.toLowerCase().includes(q) || q.includes(a.name.toLowerCase()));
        return {
          status: 200,
          body: JSON.stringify({
            data: matches.map((a) => ({ id: a.dzId, name: a.name, nb_fan: 100000, nb_album: 5 })),
          }),
        };
      }
      if (pathname === '/search/album') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const matches = ALL_CATALOG_ARTISTS.filter(
          (a) => q.includes(a.album.title.toLowerCase()) || q.includes(a.name.toLowerCase())
        );
        return {
          status: 200,
          body: JSON.stringify({ data: matches.map((a) => dzAlbumJson(a)) }),
        };
      }
      if (pathname === '/search/track') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const rows = [];
        for (const a of ALL_CATALOG_ARTISTS) {
          for (let i = 0; i < a.tracks.length; i++) {
            const t = a.tracks[i];
            if (q.includes(t.title.toLowerCase()) || q.includes(a.name.toLowerCase())) {
              rows.push(dzTrackJson(a, t, i + 1));
            }
          }
        }
        return { status: 200, body: JSON.stringify({ total: rows.length, data: rows.slice(0, 10) }) };
      }
    }

    return { status: 404, body: '' };
  };
}

// ============================================================================
// Mornye QuickJS Host Runtime Simulator inside Clean node:vm Sandbox
// ============================================================================

function createMornyeSandbox(options) {
  const opts = options || {};
  const store = new Map();
  const httpLog = [];
  const logs = [];
  const sleeps = [];

  // Mutable clock so tests can simulate morning/afternoon/evening/late_night & TTL expiry
  const clock = {
    hour: opts.hour !== undefined ? opts.hour : 9,
    offsetMinutes: opts.offsetMinutes !== undefined ? opts.offsetMinutes : 300, // UTC-5 (Colombia)
    nowMs: opts.nowMs !== undefined ? opts.nowMs : Date.UTC(2026, 11, 24, 14, 0, 0),
  };

  const networkHandler = createMockNetworkHandler({
    nowSec: Math.floor(clock.nowMs / 1000),
    emptyListens: Boolean(opts.emptyListens),
    stats204: Boolean(opts.stats204),
    cf204: Boolean(opts.cf204),
    mbOutage: Boolean(opts.mbOutage),
    labsOutage: Boolean(opts.labsOutage),
    noMbids: Boolean(opts.noMbids),
    allRecent: Boolean(opts.allRecent),
  });

  // Custom Date inside VM so TTL checks respect simulated clock.nowMs
  const RealDate = Date;
  class MockDate extends RealDate {
    constructor(...args) {
      if (args.length === 0) {
        super(clock.nowMs);
      } else {
        super(...args);
      }
    }
    static now() {
      return clock.nowMs;
    }
  }

  let registeredExtension = null;

  const sandboxGlobals = {
    Date: MockDate,
    URL,
    URLSearchParams,
    console,
    registerExtension(ext) {
      registeredExtension = ext;
      sandboxGlobals.extension = ext;
    },
    http: {
      get(url, headers) {
        httpLog.push({ method: 'GET', url, headers: Object.assign({}, headers || {}) });
        const res = networkHandler(url, headers || {});
        const status = res.status || 0;
        return {
          status,
          statusCode: status,
          ok: status >= 200 && status < 300,
          url,
          headers: res.headers || {},
          body: typeof res.body === 'string' ? res.body : JSON.stringify(res.body || ''),
        };
      },
    },
    fetch(url, init) {
      const res = sandboxGlobals.http.get(url, init && init.headers);
      return {
        ok: res.ok,
        status: res.status,
        statusText: res.ok ? 'OK' : 'Error',
        url: res.url,
        headers: res.headers,
        text: () => res.body,
        json: () => {
          try {
            return JSON.parse(res.body);
          } catch (_) {
            return undefined;
          }
        },
      };
    },
    storage: {
      get(key, fallback) {
        if (!store.has(key)) return fallback;
        // Deep clone via JSON just like Mornye storage.json
        return JSON.parse(store.get(key));
      },
      set(key, value) {
        store.set(key, JSON.stringify(value));
        return true;
      },
      remove(key) {
        return store.delete(key);
      },
    },
    gobackend: {
      getLocalTime() {
        return {
          year: 2026,
          month: 12,
          day: 24,
          hour: clock.hour,
          minute: 15,
          second: 0,
          weekday: 4,
          offsetMinutes: clock.offsetMinutes,
          timezone: 'America/Bogota',
          timestamp: Math.floor(clock.nowMs / 1000),
        };
      },
    },
    matching: {
      compareStrings(a, b) {
        const na = String(a || '').trim().toLowerCase();
        const nb = String(b || '').trim().toLowerCase();
        return na === nb ? 1.0 : 0.5;
      },
      compareDuration(ms1, ms2, tol = 3000) {
        return Math.abs(Number(ms1) - Number(ms2)) <= tol;
      },
      normalizeString(s) {
        return String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
      },
    },
    log: {
      debug: (...a) => logs.push({ level: 'debug', args: a }),
      info: (...a) => logs.push({ level: 'info', args: a }),
      warn: (...a) => logs.push({ level: 'warn', args: a }),
      error: (...a) => logs.push({ level: 'error', args: a }),
    },
    utils: {
      sleep(ms) {
        sleeps.push(ms);
        return true;
      },
    },
  };

  sandboxGlobals.globalThis = sandboxGlobals;

  function loadDistBundle() {
    const code = fs.readFileSync(DIST_INDEX_PATH, 'utf8');
    const context = vm.createContext(sandboxGlobals);
    // Clean QuickJS-like sandbox: NO require, NO module, NO exports, NO process!
    vm.runInContext(code, context, { filename: 'dist/index.js' });
    assert.ok(registeredExtension, 'dist/index.js must call registerExtension()');
    return registeredExtension;
  }

  function loadSrcEntry() {
    const context = vm.createContext(sandboxGlobals);
    const modCache = new Map();

    function loadCjsModule(absPath) {
      if (modCache.has(absPath)) {
        return modCache.get(absPath).exports;
      }
      const mod = { exports: {} };
      modCache.set(absPath, mod);

      const src = fs.readFileSync(absPath, 'utf8');
      const wrapped = `(function (exports, require, module, __filename, __dirname) {\n${src}\n})`;
      const fn = vm.runInContext(wrapped, context, { filename: absPath });

      function localRequire(spec) {
        assert.ok(spec.startsWith('./') || spec.startsWith('../'), `Disallowed non-relative require: ${spec}`);
        const base = path.resolve(path.dirname(absPath), spec);
        const resolved = fs.existsSync(base) && fs.statSync(base).isFile() ? base : `${base}.js`;
        return loadCjsModule(resolved);
      }

      fn(mod.exports, localRequire, mod, absPath, path.dirname(absPath));
      return mod.exports;
    }

    loadCjsModule(SRC_INDEX_PATH);
    assert.ok(registeredExtension, 'src/index.js must call registerExtension()');
    return registeredExtension;
  }

  return {
    loadDistBundle,
    loadSrcEntry,
    clock,
    store,
    httpLog,
    logs,
    sleeps,
  };
}

function assertNotPromise(val, label) {
  assert.equal(
    Boolean(val && (typeof val === 'object' || typeof val === 'function') && typeof val.then === 'function'),
    false,
    `${label} MUST be strictly synchronous and never return a Promise`
  );
}

function assertMornyeTrackSchema(track, label) {
  assert.ok(track && typeof track === 'object', `${label}: track must be an object`);
  assert.equal(typeof track.id, 'string', `${label}: id must be string`);
  assert.ok(track.id.length > 0, `${label}: id must be non-empty`);
  assert.equal(typeof track.name, 'string', `${label}: name must be string`);
  assert.ok(track.name.length > 0, `${label}: name must be non-empty`);
  assert.equal(typeof track.artists, 'string', `${label}: artists MUST be string, NOT array`);
  assert.equal(Array.isArray(track.artists), false, `${label}: artists MUST NOT be array`);
  assert.ok(track.artists.length > 0, `${label}: artists must be non-empty`);
  assert.equal(typeof track.album_name, 'string', `${label}: album_name must be present as string`);
  assert.equal(Number.isInteger(track.duration_ms), true, `${label}: duration_ms must be integer`);
  assert.ok(track.duration_ms >= 0, `${label}: duration_ms must be >= 0`);
  assert.equal(typeof track.isrc, 'string', `${label}: isrc must be string`);
  assert.equal(typeof track.cover_url, 'string', `${label}: cover_url must be string`);
}

// ============================================================================
// 1. manifest.json Schema Validation (per #5 Mornye manifest.rs)
// ============================================================================

test('manifest.json conforms strictly to Mornye manifest.rs contract', () => {
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));

  assert.equal(manifest.name, 'mornye-ml-mixes');
  assert.match(manifest.name, /^[a-z0-9][a-z0-9._-]{0,127}$/);
  assert.match(manifest.version, /^\d+\.\d+\.\d+/);
  assert.equal(typeof manifest.description, 'string');
  assert.ok(manifest.description.trim().length > 0);
  assert.equal(manifest.icon, 'icon.png');
  assert.equal(manifest.minAppVersion, '5.3.0');
  assert.deepEqual(manifest.type, ['metadata_provider']);

  // Permissions
  assert.equal(manifest.permissions.storage, true);
  assert.deepEqual(
    manifest.permissions.network.slice().sort(),
    [
      'api.deezer.com',
      'api.listenbrainz.org',
      'coverartarchive.org',
      'labs.api.listenbrainz.org',
      'musicbrainz.org',
    ]
  );

  // Capabilities
  assert.equal(manifest.capabilities.homeFeed, true);
  assert.equal(manifest.capabilities.relatedTracks, true);
  assert.equal(Number.isInteger(manifest.capabilities.actionTimeoutSeconds), true);
  assert.ok(
    manifest.capabilities.actionTimeoutSeconds >= 1 && manifest.capabilities.actionTimeoutSeconds <= 120,
    'actionTimeoutSeconds must be an integer in 1..=120'
  );
  assert.ok(
    manifest.capabilities.networkTimeoutSeconds >= 5 && manifest.capabilities.networkTimeoutSeconds <= 300
  );

  // All 5 settings + 3 button actions
  const byKey = new Map(manifest.settings.map((s) => [s.key, s]));
  assert.equal(manifest.settings.length, 8);

  const userSetting = byKey.get('listenbrainz_username');
  assert.equal(userSetting.type, 'string');
  assert.equal(userSetting.required, true);
  assert.equal(userSetting.default, undefined, 'Must not hardcode a default username');

  assert.deepEqual(byKey.get('history_limit').options, ['200', '500', '1000']);
  assert.equal(byKey.get('history_limit').default, '500');
  assert.deepEqual(byKey.get('num_clusters').options, ['3', '4', '5']);
  assert.equal(byKey.get('num_clusters').default, '4');
  assert.deepEqual(byKey.get('exploration_weight').options, ['0.2', '0.4', '0.6', '0.8']);
  assert.equal(byKey.get('exploration_weight').default, '0.4');
  assert.deepEqual(byKey.get('cache_ttl_hours').options, ['6', '12', '24', '48']);
  assert.equal(byKey.get('cache_ttl_hours').default, '12');

  assert.equal(byKey.get('test_connection').type, 'button');
  assert.equal(byKey.get('test_connection').action, 'testConnection');
  assert.equal(byKey.get('retrain_model').type, 'button');
  assert.equal(byKey.get('retrain_model').action, 'retrainModel');
  assert.equal(byKey.get('clear_cache').type, 'button');
  assert.equal(byKey.get('clear_cache').action, 'clearCache');
});

// ============================================================================
// 2. Full End-to-End Mornye QuickJS Runtime Tests (BOTH src/index.js & dist/index.js)
// ============================================================================

for (const target of ['src/index.js', 'dist/index.js']) {
  test(`[${target}] end-to-end Mornye QuickJS runtime: lifecycle, home feed, caching, circadian slots, playlist/album/track, related tracks`, () => {
    const sb = createMornyeSandbox({ hour: 9, offsetMinutes: 300 });
    const ext = target === 'dist/index.js' ? sb.loadDistBundle() : sb.loadSrcEntry();

    // Missing initialize() fallback (#5 gotcha): must NOT crash when settings are empty
    const uninitConn = ext.testConnection();
    assertNotPromise(uninitConn, 'testConnection() uninitialized');
    assert.equal(uninitConn.success, false);
    assert.equal(typeof uninitConn.error, 'string');

    const uninitFeed = ext.getHomeFeed();
    assertNotPromise(uninitFeed, 'getHomeFeed() uninitialized');
    assert.equal(uninitFeed.success, false);
    assert.equal(typeof uninitFeed.error, 'string');

    // Initialize with ItsZekken
    const initRet = ext.initialize({
      listenbrainz_username: TEST_USER,
      history_limit: '500',
      num_clusters: '4',
      exploration_weight: '0.4',
      cache_ttl_hours: '12',
    });
    assertNotPromise(initRet, 'initialize()');

    // testConnection()
    const conn = ext.testConnection();
    assertNotPromise(conn, 'testConnection()');
    assert.equal(conn.success, true);
    assert.equal(typeof conn.message, 'string');
    assert.ok(conn.message.includes(TEST_USER));

    // First getHomeFeed() (morning, 9h -> "Buenos días")
    const feedMorning = ext.getHomeFeed();
    assertNotPromise(feedMorning, 'getHomeFeed() morning');
    assert.equal(feedMorning.success, true);
    assert.equal(feedMorning.greeting, 'Buenos días');
    assert.equal(feedMorning.sections.length, 4, 'Home feed must return all 4 required sections');

    const [secNow, secClusters, secWeek, secDiscovery] = feedMorning.sections;
    assert.equal(secNow.title, 'Mix para este momento');
    assert.equal(secNow.items.length, 1);
    assert.equal(secNow.items[0].type, 'playlist');
    assert.equal(secNow.items[0].artists, 'Mornye ML Mixes');

    assert.equal(secClusters.title, 'Tus Mixes por Clúster');
    assert.ok(secClusters.items.length >= 3 && secClusters.items.length <= 5, `Expected 3-5 cluster mixes, got ${secClusters.items.length}`);
    for (const item of secClusters.items) {
      assert.equal(item.type, 'playlist');
      assert.equal(typeof item.artists, 'string');
      assert.ok(item.description.includes('%'), `Cluster description must include discovery %, got: ${item.description}`);
      assert.ok(item.description.includes('·'), `Cluster description must include tag separator, got: ${item.description}`);
    }

    assert.equal(secWeek.title, 'Álbumes recomendados para tu semana');
    assert.ok(secWeek.items.length >= 1);
    assert.equal(secWeek.items[0].type, 'album');
    assert.equal(typeof secWeek.items[0].artists, 'string');

    assert.equal(secDiscovery.title, 'Descubrimiento profundo de álbumes');
    assert.ok(secDiscovery.items.length >= 1);
    assert.equal(secDiscovery.items[0].type, 'album');
    assert.equal(typeof secDiscovery.items[0].artists, 'string');

    // Second getHomeFeed() MUST be an instant cache hit with ZERO new HTTP requests,
    // even as local time shifts across afternoon, evening, and late night!
    const callsAfterTrain = sb.httpLog.length;

    sb.clock.hour = 15;
    const feedAfternoon = ext.getHomeFeed();
    assertNotPromise(feedAfternoon, 'getHomeFeed() afternoon');
    assert.equal(feedAfternoon.success, true);
    assert.equal(feedAfternoon.greeting, 'Buenas tardes');
    assert.equal(sb.httpLog.length, callsAfterTrain, 'Afternoon cached getHomeFeed() must make 0 HTTP calls');

    sb.clock.hour = 20;
    const feedEvening = ext.getHomeFeed();
    assert.equal(feedEvening.greeting, 'Buenas noches');
    assert.equal(sb.httpLog.length, callsAfterTrain, 'Evening cached getHomeFeed() must make 0 HTTP calls');

    sb.clock.hour = 2;
    const feedLateNight = ext.getHomeFeed();
    assert.equal(feedLateNight.greeting, 'Madrugada musical');
    assert.equal(sb.httpLog.length, callsAfterTrain, 'Late night cached getHomeFeed() must make 0 HTTP calls');
    assert.notEqual(
      feedMorning.sections[0].items[0].id,
      feedLateNight.sections[0].items[0].id,
      'Circadian mix ID should adapt dynamically to current time slot'
    );

    // getPlaylist(id)
    const clusterMixId = secClusters.items[0].id;
    const playlist = ext.getPlaylist(clusterMixId);
    assertNotPromise(playlist, 'getPlaylist()');
    assert.ok(playlist && typeof playlist === 'object');
    assert.equal(playlist.id, clusterMixId);
    assert.equal(playlist.artists, 'Mornye ML Mixes');
    assert.ok(Array.isArray(playlist.tracks) && playlist.tracks.length > 0);
    assert.equal(playlist.total_tracks, playlist.tracks.length);
    for (const trk of playlist.tracks) {
      assertMornyeTrackSchema(trk, `${target} getPlaylist track`);
    }
    assert.ok(
      playlist.tracks.some((t) => t.isrc && t.isrc.length > 0),
      'Enriched playlist tracks should include ISRCs'
    );

    // getAlbum(id) -> non-empty verified tracklist
    const albumId = secWeek.items[0].id;
    const album = ext.getAlbum(albumId);
    assertNotPromise(album, 'getAlbum()');
    assert.ok(album && typeof album === 'object');
    assert.equal(typeof album.artists, 'string');
    assert.ok(Array.isArray(album.tracks) && album.tracks.length > 0, 'getAlbum() must return non-empty verified tracklist');
    for (const trk of album.tracks) {
      assertMornyeTrackSchema(trk, `${target} getAlbum track`);
    }

    // getTrack(id)
    const sampleTrack = album.tracks[0];
    const resolvedTrack = ext.getTrack(sampleTrack.id);
    assertNotPromise(resolvedTrack, 'getTrack()');
    assertMornyeTrackSchema(resolvedTrack, `${target} getTrack`);
    assert.equal(resolvedTrack.name, sampleTrack.name);
    assert.equal(ext.getTrack('track:dz:999999999'), null);

    // getRelatedTracks(seeds, options) with BOTH array seeds AND single track defensively
    const seed1 = {
      id: 'track:dz:10021',
      deezer_id: '10021',
      name: '15 Step',
      artists: 'Radiohead',
      album_name: 'In Rainbows',
      isrc: 'GBAYE0700301',
      duration_ms: 237000,
    };
    const seed2 = {
      id: 'track:dz:10001',
      deezer_id: '10001',
      name: 'Alison',
      artists: 'Slowdive',
      album_name: 'Souvlaki',
      isrc: 'GBBBN9300101',
      duration_ms: 231000,
    };

    const relatedArr = ext.getRelatedTracks([seed1, seed2], { limit: 8 });
    assertNotPromise(relatedArr, 'getRelatedTracks(array)');
    assert.ok(Array.isArray(relatedArr) && relatedArr.length > 0 && relatedArr.length <= 8);
    for (const rt of relatedArr) {
      assertMornyeTrackSchema(rt, `${target} getRelatedTracks(array)`);
      assert.notEqual(rt.id, seed1.id, 'Must exclude seed1');
      assert.notEqual(rt.id, seed2.id, 'Must exclude seed2');
      assert.notEqual(rt.isrc, seed1.isrc, 'Must exclude seed1 by ISRC');
      assert.notEqual(rt.isrc, seed2.isrc, 'Must exclude seed2 by ISRC');
    }

    const relatedSingle = ext.getRelatedTracks(seed1, { limit: 5 });
    assertNotPromise(relatedSingle, 'getRelatedTracks(single)');
    assert.ok(Array.isArray(relatedSingle) && relatedSingle.length > 0 && relatedSingle.length <= 5);
    assert.equal(relatedSingle.some((t) => t.id === seed1.id), false, 'Single seed must be excluded');

    // TTL expiration triggers fresh retrain
    const callsBeforeExpiry = sb.httpLog.length;
    sb.clock.nowMs += 13 * 3600 * 1000; // advance 13h > cache_ttl_hours (12h)
    const feedExpired = ext.getHomeFeed();
    assert.equal(feedExpired.success, true);
    assert.ok(sb.httpLog.length > callsBeforeExpiry, 'Expired cache TTL must trigger fresh retrain');

    // Verify all manifest button actions exist on registered extension
    const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    for (const s of manifest.settings) {
      if (s.type === 'button') {
        assert.equal(typeof ext[s.action], 'function', `Button action ${s.action} must be a function on extension`);
      }
    }

    // searchTracks(query, limit)
    const searchRes = ext.searchTracks('Radiohead', 5);
    assertNotPromise(searchRes, 'searchTracks()');
    assert.ok(searchRes && Array.isArray(searchRes.tracks) && searchRes.tracks.length > 0);
    assert.equal(typeof searchRes.total, 'number');
    for (const trk of searchRes.tracks) {
      assertMornyeTrackSchema(trk, `${target} searchTracks`);
    }

    // retrainModel() and clearCache()
    const retrain = ext.retrainModel();
    assertNotPromise(retrain, 'retrainModel()');
    assert.equal(retrain.success, true);
    assert.equal(typeof retrain.message, 'string');

    const cleared = ext.clearCache();
    assertNotPromise(cleared, 'clearCache()');
    assert.equal(cleared.success, true);
    assert.equal(typeof cleared.message, 'string');
    assert.equal(sb.store.size, 0, 'clearCache() must remove all cached entries and model from storage');

    // cleanup() must not throw or return Promise
    assertNotPromise(ext.cleanup(), 'cleanup()');
  });
}

// ============================================================================
// 3. Edge Cases: 0 Listens, CF 204 Fallback, MB/Labs Outage Fallback
// ============================================================================

test('edge cases: new ListenBrainz user with 0 listens fails gracefully without crashing', () => {
  const sb = createMornyeSandbox({ emptyListens: true });
  const ext = sb.loadDistBundle();
  ext.initialize({ listenbrainz_username: 'FreshUserZero' });

  const conn = ext.testConnection();
  assertNotPromise(conn, 'testConnection 0 listens');
  assert.equal(conn.success, false);
  assert.equal(typeof conn.error, 'string');
  assert.ok(conn.error.includes('0 escuchas'), `Expected Spanish 0-listen message, got: ${conn.error}`);

  const feed = ext.getHomeFeed();
  assertNotPromise(feed, 'getHomeFeed 0 listens');
  assert.equal(feed.success, false);
  assert.equal(typeof feed.error, 'string');
});

test('edge cases: CF 204 No Content and MusicBrainz/Labs outage fallbacks still produce valid 4-section home feed', () => {
  // CF 204 fallback
  const sbCf = createMornyeSandbox({ cf204: true, hour: 15 });
  const extCf = sbCf.loadDistBundle();
  extCf.initialize({ listenbrainz_username: TEST_USER, num_clusters: '4' });
  const feedCf = extCf.getHomeFeed();
  assertNotPromise(feedCf, 'getHomeFeed cf204');
  assert.equal(feedCf.success, true);
  assert.equal(feedCf.sections.length, 4);

  // Full MusicBrainz + ListenBrainz Labs outage + all listens recent/fatigued -> still renders all 4 sections
  const sbOutage = createMornyeSandbox({
    mbOutage: true,
    labsOutage: true,
    cf204: true,
    allRecent: true,
    hour: 20,
  });
  const extOutage = sbOutage.loadDistBundle();
  extOutage.initialize({ listenbrainz_username: TEST_USER, num_clusters: '3' });
  const feedOutage = extOutage.getHomeFeed();
  assertNotPromise(feedOutage, 'getHomeFeed MB/Labs outage');
  assert.equal(feedOutage.success, true);
  assert.equal(feedOutage.sections.length, 4, 'All 4 sections (including deep discovery fallback) must render during MB/Labs outage');
  assert.equal(feedOutage.sections[3].title, 'Descubrimiento profundo de álbumes');
  assert.ok(feedOutage.sections[3].items.length >= 1);
});

test('regression (#17): no-MBID listens resolve MBIDs via MusicBrainz and trigger ListenBrainz Labs discovery', () => {
  const sb = createMornyeSandbox({ noMbids: true, stats204: true, cf204: true, hour: 10 });
  const ext = sb.loadDistBundle();
  ext.initialize({ listenbrainz_username: TEST_USER, num_clusters: '4' });

  const feed = ext.getHomeFeed();
  assertNotPromise(feed, 'getHomeFeed noMbids');
  assert.equal(feed.success, true);
  assert.equal(feed.sections.length, 4);

  const labsCalls = sb.httpLog.filter((r) => r.url.includes('labs.api.listenbrainz.org/similar-artists/json'));
  assert.ok(labsCalls.length >= 1, 'ListenBrainz Labs similar-artists must be invoked using MB-resolved artist MBIDs');
});

test('regression (#17): getRelatedTracks handles unseen seed artists outside user history (cold start and cached model)', () => {
  const unseenSeed = {
    id: 'ext:queen:bohemian',
    name: 'Bohemian Rhapsody',
    artists: 'Queen',
    album_name: 'A Night at the Opera',
    isrc: 'GBUM71029604',
    duration_ms: 354000,
  };

  // 1. Cold start (no trained model in storage)
  const sbCold = createMornyeSandbox({ hour: 15 });
  const extCold = sbCold.loadDistBundle();
  const coldRelated = extCold.getRelatedTracks([unseenSeed], { limit: 6 });
  assertNotPromise(coldRelated, 'getRelatedTracks unseen cold');
  assert.ok(coldRelated.length >= 3 && coldRelated.length <= 6, `Expected >=3 tracks via Deezer+Labs on cold start, got ${coldRelated.length}`);
  assert.equal(coldRelated.some((t) => t.name === 'Bohemian Rhapsody'), false, 'Seed track must be excluded');
  assert.ok(
    coldRelated.some((t) => t.artists.includes('David Bowie')),
    'Should discover similar artist David Bowie via MB+Labs for unseen seed Queen'
  );
  for (const rt of coldRelated) {
    assertMornyeTrackSchema(rt, 'unseen cold getRelatedTracks');
  }

  // 2. Warm cache (existing user model for ItsZekken must NOT drown out Queen/David Bowie)
  const sbWarm = createMornyeSandbox({ hour: 15 });
  const extWarm = sbWarm.loadDistBundle();
  extWarm.initialize({ listenbrainz_username: TEST_USER, num_clusters: '4' });
  const feed = extWarm.getHomeFeed();
  assert.equal(feed.success, true);

  const warmRelated = extWarm.getRelatedTracks(unseenSeed, { limit: 4 });
  assertNotPromise(warmRelated, 'getRelatedTracks unseen warm');
  assert.ok(warmRelated.length >= 3 && warmRelated.length <= 4);
  assert.equal(warmRelated.some((t) => t.isrc === unseenSeed.isrc), false, 'Seed track must be excluded');
  const relevantCount = warmRelated.filter(
    (t) => t.artists.includes('Queen') || t.artists.includes('David Bowie')
  ).length;
  assert.ok(
    relevantCount >= 3,
    `Expected unseen-seed related tracks to prioritize Queen/David Bowie over cached mixes, got ${warmRelated.map((t) => t.artists).join(', ')}`
  );
});

// ============================================================================
// 4. Reproducible .sflx Package & Standalone dist/index.js Verification
// ============================================================================

test('packaging: dist/mornye-ml-mixes.sflx contains required files and dist/index.js has zero runtime require/import/async/await', () => {
  assert.ok(fs.existsSync(DIST_INDEX_PATH), 'dist/index.js must exist');
  assert.ok(fs.existsSync(DIST_SFLX_PATH), 'dist/mornye-ml-mixes.sflx must exist');

  // Parse ZIP entries directly using built-in node:zlib (zero external deps)
  const zipBuf = fs.readFileSync(DIST_SFLX_PATH);
  const eocdOffset = zipBuf.length - 22;
  assert.equal(zipBuf.readUInt32LE(eocdOffset), 0x06054b50, 'Valid ZIP EOCD signature');
  const entryCount = zipBuf.readUInt16LE(eocdOffset + 10);
  const cdOffset = zipBuf.readUInt32LE(eocdOffset + 16);

  const entries = new Map();
  let ptr = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    assert.equal(zipBuf.readUInt32LE(ptr), 0x02014b50);
    const method = zipBuf.readUInt16LE(ptr + 10);
    const modTime = zipBuf.readUInt16LE(ptr + 12);
    const modDate = zipBuf.readUInt16LE(ptr + 14);
    const compSize = zipBuf.readUInt32LE(ptr + 20);
    const uncompSize = zipBuf.readUInt32LE(ptr + 24);
    const nameLen = zipBuf.readUInt16LE(ptr + 28);
    const extraLen = zipBuf.readUInt16LE(ptr + 30);
    const commentLen = zipBuf.readUInt16LE(ptr + 32);
    const lfhOffset = zipBuf.readUInt32LE(ptr + 42);
    const name = zipBuf.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');

    assert.equal(method, 8, `${name} must use ZIP_DEFLATED`);
    assert.equal(modTime, 0x0000, `${name} must have deterministic 2020-01-01 timestamp`);
    assert.equal(modDate, 0x5021, `${name} must have deterministic 2020-01-01 date`);

    const lfhNameLen = zipBuf.readUInt16LE(lfhOffset + 26);
    const lfhExtraLen = zipBuf.readUInt16LE(lfhOffset + 28);
    const dataStart = lfhOffset + 30 + lfhNameLen + lfhExtraLen;
    const inflated = zlib.inflateRawSync(zipBuf.subarray(dataStart, dataStart + compSize));
    assert.equal(inflated.length, uncompSize);
    entries.set(name, inflated);

    ptr += 46 + nameLen + extraLen + commentLen;
  }

  assert.deepEqual(
    Array.from(entries.keys()).sort(),
    ['LICENSE', 'icon.png', 'index.js', 'manifest.json']
  );

  // Verify packaged manifest.json & index.js match workspace files
  const packagedManifest = JSON.parse(entries.get('manifest.json').toString('utf8'));
  const diskManifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  assert.deepEqual(packagedManifest, diskManifest);

  const distCode = fs.readFileSync(DIST_INDEX_PATH, 'utf8');
  assert.equal(entries.get('index.js').toString('utf8'), distCode);

  // Strip comments and string literals to verify zero runtime require/import/async/await
  const stripped = distCode
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/[^\n]*/g, '')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/"(?:\\.|[^"\\])*"/g, '""');

  assert.equal(/\brequire\s*\(/.test(stripped), false, 'dist/index.js must have zero runtime require() calls');
  assert.equal(/\bimport\s+/.test(stripped), false, 'dist/index.js must have zero ES import statements');
  assert.equal(/\bexport\s+/.test(stripped), false, 'dist/index.js must have zero ES export statements');
  assert.equal(/\basync\s+(?:function|\(|[a-zA-Z_$])/.test(stripped), false, 'dist/index.js must have zero async keywords');
  assert.equal(/\bawait\s+/.test(stripped), false, 'dist/index.js must have zero await keywords');
});

// ============================================================================
// 5. Adversarial End-to-End Integration Test (Exact Eclectic Bug-Report Repro)
// ============================================================================

function createAdversarialSandbox() {
  const nowSec = Math.floor(Date.UTC(2026, 11, 24, 15, 0, 0) / 1000);
  const nowMs = nowSec * 1000;
  const day = 86400;

  const DEEZER_GENRES = [
    { id: 132, name: 'Pop' },
    { id: 152, name: 'Rock' },
    { id: 197, name: 'Reggaeton' },
    { id: 85, name: 'Alternative' },
    { id: 16, name: 'Asian Music' },
  ];

  const ADV_ARTISTS = [
    // Scene 1: Modern Reggaeton & Trap Latino (1990s solo birth years, 2020s releases)
    {
      scene: 'latin_urbano',
      name: 'Bad Bunny',
      mbid: 'a0000001-0000-4000-8000-000000000001',
      dzId: 201,
      type: 'Person',
      beginYear: 1994,
      area: 'Puerto Rico',
      genres: ['reggaeton', 'trap latino', 'urbano latino'],
      userTags: ['pop', 'latin', 'spanish', 'seen live', 'puerto rican'],
      album: { title: 'Un Verano Sin Ti', rgMbid: 'b0000001-0000-4000-8000-000000000001', dzId: 2001, year: '2022-05-06', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20001, title: 'Tití Me Preguntó', dur: 243, isrc: 'QMFME2200001', year: 2022 },
        { id: 20002, title: 'Moscow Mule', dur: 245, isrc: 'QMFME2200002', year: 2022 },
        { id: 20003, title: 'Efecto', dur: 213, isrc: 'QMFME2200003', year: 2022 },
        { id: 20004, title: 'Me Porto Bonito', dur: 178, isrc: 'QMFME2200004', year: 2022 },
        // Multi-genre off-genre recording by Bad Bunny (must NOT pollute Reggaeton mix!)
        {
          id: 20005,
          title: 'Otro Atardecer (Indie Acoustic)',
          dur: 244,
          isrc: 'QMFME2200005',
          year: 2022,
          recordingGenres: ['indie rock', 'dream pop'],
          rgGenres: ['indie rock', 'dream pop'],
          isMultiGenreOffTrack: true,
        },
      ],
    },
    {
      scene: 'latin_urbano',
      name: 'Feid',
      mbid: 'a0000002-0000-4000-8000-000000000002',
      dzId: 202,
      type: 'Person',
      beginYear: 1992,
      area: 'Colombia',
      genres: ['reggaeton', 'trap latino'],
      userTags: ['colombian', 'latin', 'favorites'],
      album: { title: 'FELIZ CUMPLEAÑOS FERXXO', rgMbid: 'b0000002-0000-4000-8000-000000000002', dzId: 2002, year: '2022-09-14', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20011, title: 'Normal', dur: 171, isrc: 'USUM72200011', year: 2022 },
        { id: 20012, title: 'Hey Mor', dur: 196, isrc: 'USUM72200012', year: 2022 },
        { id: 20013, title: 'Feliz Cumpleaños Ferxxo', dur: 155, isrc: 'USUM72200013', year: 2022 },
      ],
    },
    {
      scene: 'latin_urbano',
      name: 'Rauw Alejandro',
      mbid: 'a0000003-0000-4000-8000-000000000003',
      dzId: 203,
      type: 'Person',
      beginYear: 1993,
      area: 'Puerto Rico',
      genres: ['reggaeton', 'trap latino', 'urbano latino'],
      userTags: ['puerto rican', 'pop'],
      album: { title: 'Vice Versa', rgMbid: 'b0000003-0000-4000-8000-000000000003', dzId: 2003, year: '2021-06-25', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20021, title: 'Todo De Ti', dur: 199, isrc: 'USSD12100021', year: 2021 },
        { id: 20022, title: 'Cúrame', dur: 164, isrc: 'USSD12100022', year: 2021 },
        { id: 20023, title: '2/Catorce', dur: 205, isrc: 'USSD12100023', year: 2021 },
      ],
    },
    {
      scene: 'latin_urbano',
      name: 'Karol G',
      mbid: 'a0000004-0000-4000-8000-000000000004',
      dzId: 204,
      type: 'Person',
      beginYear: 1991,
      area: 'Colombia',
      genres: ['reggaeton', 'urbano latino'],
      userTags: ['pop', 'latin', 'female vocalists'],
      album: { title: 'Mañana Será Bonito', rgMbid: 'b0000004-0000-4000-8000-000000000004', dzId: 2004, year: '2023-02-24', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20031, title: 'Provenza', dur: 210, isrc: 'USUM72300031', year: 2023 },
        { id: 20032, title: 'TQG', dur: 199, isrc: 'USUM72300032', year: 2023 },
        { id: 20033, title: 'Mientras Me Curo del Cora', dur: 164, isrc: 'USUM72300033', year: 2023 },
      ],
    },
    {
      scene: 'latin_urbano',
      name: 'Mora',
      mbid: 'a0000005-0000-4000-8000-000000000005',
      dzId: 205,
      type: 'Person',
      beginYear: 1996,
      area: 'Puerto Rico',
      genres: ['reggaeton', 'trap latino'],
      userTags: ['puerto rican', 'urbano'],
      album: { title: 'Microdosis', rgMbid: 'b0000005-0000-4000-8000-000000000005', dzId: 2005, year: '2022-04-01', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20041, title: 'Memorias', dur: 196, isrc: 'QM7282200041', year: 2022 },
        { id: 20042, title: 'La Inocente', dur: 202, isrc: 'QM7282200042', year: 2022 },
        { id: 20043, title: 'Modelito', dur: 185, isrc: 'QM7282200043', year: 2022 },
      ],
    },
    // Scene 2: J-Rock (Japanese Kanji/Kana titles & names)
    {
      scene: 'j_rock',
      name: 'TK from 凛として時雨',
      mbid: 'a0000006-0000-4000-8000-000000000006',
      dzId: 206,
      type: 'Person',
      beginYear: 1982,
      area: 'Japan',
      genres: ['j-rock', 'post-hardcore', 'math rock'],
      userTags: ['japanese', 'male vocalists', 'rock'],
      album: { title: 'Fantastic Magic', rgMbid: 'b0000006-0000-4000-8000-000000000006', dzId: 2006, year: '2014-08-27', genreId: 152, genre: 'Rock' },
      tracks: [
        { id: 20051, title: 'unravel', dur: 238, isrc: 'JPU901400051', year: 2014 },
        { id: 20052, title: 'Signal', dur: 318, isrc: 'JPU901400052', year: 2014 },
        { id: 20053, title: '片羽の蝶', dur: 265, isrc: 'JPU901400053', year: 2014 },
      ],
    },
    {
      scene: 'j_rock',
      name: '凛として時雨',
      mbid: 'a0000007-0000-4000-8000-000000000007',
      dzId: 207,
      type: 'Group',
      beginYear: 2002,
      area: 'Japan',
      genres: ['j-rock', 'post-hardcore', 'math rock'],
      userTags: ['japanese', 'rock'],
      album: { title: 'imperfect', rgMbid: 'b0000007-0000-4000-8000-000000000007', dzId: 2007, year: '2013-04-10', genreId: 152, genre: 'Rock' },
      tracks: [
        { id: 20061, title: 'abnormalize', dur: 218, isrc: 'JPU901300061', year: 2013 },
        { id: 20062, title: '想像のSecurity', dur: 212, isrc: 'JPU901300062', year: 2013 },
        { id: 20063, title: 'Beautiful Circus', dur: 196, isrc: 'JPU901300063', year: 2013 },
      ],
    },
    // Scene 3: UK Alt-Rock / Art Rock (90s/00s)
    {
      scene: 'alt_rock',
      name: 'Radiohead',
      mbid: 'a0000008-0000-4000-8000-000000000008',
      dzId: 208,
      type: 'Group',
      beginYear: 1985,
      area: 'United Kingdom',
      genres: ['alternative rock', 'art rock', 'experimental rock'],
      userTags: ['british', 'seen live', 'rock', 'electronic'],
      album: { title: 'OK Computer', rgMbid: 'b0000008-0000-4000-8000-000000000008', dzId: 2008, year: '1997-05-21', genreId: 85, genre: 'Alternative' },
      tracks: [
        { id: 20071, title: 'Paranoid Android', dur: 383, isrc: 'GBAYE9700071', year: 1997 },
        { id: 20072, title: 'Karma Police', dur: 264, isrc: 'GBAYE9700072', year: 1997 },
        { id: 20073, title: 'No Surprises', dur: 229, isrc: 'GBAYE9700073', year: 1997 },
      ],
    },
    {
      scene: 'alt_rock',
      name: 'Muse',
      mbid: 'a0000014-0000-4000-8000-000000000014',
      dzId: 214,
      type: 'Group',
      beginYear: 1994,
      area: 'United Kingdom',
      genres: ['alternative rock', 'art rock', 'progressive rock'],
      userTags: ['british', 'rock'],
      album: { title: 'Origin of Symmetry', rgMbid: 'b0000014-0000-4000-8000-000000000014', dzId: 2014, year: '2001-07-17', genreId: 85, genre: 'Alternative' },
      tracks: [
        { id: 20131, title: 'Plug In Baby', dur: 219, isrc: 'GBBKS0100131', year: 2001 },
        { id: 20132, title: 'New Born', dur: 363, isrc: 'GBBKS0100132', year: 2001 },
        { id: 20133, title: 'Bliss', dur: 252, isrc: 'GBBKS0100133', year: 2001 },
      ],
    },
    // Scene 4: Rock en Español (Uruguayan Group formed 1984, 2006-2022 releases)
    {
      scene: 'rock_latino',
      name: 'El Cuarteto de Nos',
      mbid: 'a0000009-0000-4000-8000-000000000009',
      dzId: 209,
      type: 'Group',
      beginYear: 1984,
      area: 'Uruguay',
      genres: ['rock en espanol', 'rock uruguayo', 'latin alternative'],
      userTags: ['uruguayan', 'spanish', 'latin', 'rock'],
      album: { title: 'Bipolar', rgMbid: 'b0000009-0000-4000-8000-000000000009', dzId: 2009, year: '2009-09-17', genreId: 152, genre: 'Rock' },
      tracks: [
        { id: 20081, title: 'El Hijo de Hernández', dur: 237, isrc: 'UYC110900081', year: 2009 },
        { id: 20082, title: 'Miguel Gritar', dur: 208, isrc: 'UYC110900082', year: 2009 },
        { id: 20083, title: 'Flan', dur: 215, isrc: 'UYC112200083', year: 2022 },
      ],
    },
    {
      scene: 'rock_latino',
      name: 'Soda Stereo',
      mbid: 'a0000015-0000-4000-8000-000000000015',
      dzId: 215,
      type: 'Group',
      beginYear: 1982,
      area: 'Argentina',
      genres: ['rock en espanol', 'rock argentino', 'latin alternative'],
      userTags: ['argentine', 'spanish', 'rock'],
      album: { title: 'Canción Animal', rgMbid: 'b0000015-0000-4000-8000-000000000015', dzId: 2015, year: '2006-08-07', genreId: 152, genre: 'Rock' },
      tracks: [
        { id: 20141, title: 'De Música Ligera', dur: 212, isrc: 'ARSNY0600141', year: 2006 },
        { id: 20142, title: 'Té Para Tres', dur: 147, isrc: 'ARSNY0600142', year: 2006 },
        { id: 20143, title: 'En la Ciudad de la Furia', dur: 350, isrc: 'ARSNY0600143', year: 2006 },
      ],
    },
    // Scene 5: K-Pop (Hangul titles + umbrella pop/hip hop tags)
    {
      scene: 'k_pop',
      name: 'BTS',
      mbid: 'a0000010-0000-4000-8000-000000000010',
      dzId: 210,
      type: 'Group',
      beginYear: 2013,
      area: 'South Korea',
      genres: ['k-pop'],
      userTags: ['pop', 'hip hop', 'electronic', 'korean', 'favorites'],
      album: { title: 'You Never Walk Alone', rgMbid: 'b0000010-0000-4000-8000-000000000010', dzId: 2010, year: '2017-02-13', genreId: 132, genre: 'Pop' },
      tracks: [
        { id: 20091, title: '봄날', dur: 274, isrc: 'KRA381700091', year: 2017 },
        { id: 20092, title: '피 땀 눈물', dur: 217, isrc: 'KRA381700092', year: 2017 },
        { id: 20093, title: 'Not Today', dur: 232, isrc: 'KRA381700093', year: 2017 },
      ],
    },
    {
      scene: 'k_pop',
      name: 'BLACKPINK',
      mbid: 'a0000016-0000-4000-8000-000000000016',
      dzId: 216,
      type: 'Group',
      beginYear: 2016,
      area: 'South Korea',
      genres: ['k-pop'],
      userTags: ['pop', 'hip hop', 'dance', 'korean'],
      album: { title: 'THE ALBUM', rgMbid: 'b0000016-0000-4000-8000-000000000016', dzId: 2016, year: '2020-10-02', genreId: 132, genre: 'Pop' },
      tracks: [
        { id: 20151, title: 'How You Like That', dur: 181, isrc: 'KRA492000151', year: 2020 },
        { id: 20152, title: '뚜두뚜두', dur: 209, isrc: 'KRA492000152', year: 2020 },
        { id: 20153, title: 'Lovesick Girls', dur: 192, isrc: 'KRA492000153', year: 2020 },
      ],
    },
    // Untagged artist (zero tags anywhere — MUST NOT enter any cluster or inherit PPMI tags!)
    {
      scene: 'untagged',
      name: 'Unknown Bedroom Act',
      mbid: 'a0000017-0000-4000-8000-000000000017',
      dzId: 217,
      type: 'Person',
      beginYear: 1995,
      area: 'United States',
      genres: [],
      userTags: [],
      album: { title: 'Bedroom Tape', rgMbid: 'b0000017-0000-4000-8000-000000000017', dzId: 2017, year: '2024-01-01', genreId: null, genre: null },
      tracks: [
        { id: 20161, title: 'Untitled Demo 1', dur: 180, isrc: 'USXXX2400161', year: 2024 },
        { id: 20162, title: 'Untitled Demo 2', dur: 190, isrc: 'USXXX2400162', year: 2024 },
      ],
    },
  ];

  // Discovery artists (not in listens): 1 genuine Latin Urbano, 1 off-genre poison, 1 untagged poison
  const ADV_DISCOVERY = [
    {
      scene: 'latin_urbano',
      name: 'Myke Towers',
      mbid: 'a0000011-0000-4000-8000-000000000011',
      dzId: 211,
      simTo: 'a0000001-0000-4000-8000-000000000001',
      type: 'Person',
      beginYear: 1994,
      area: 'Puerto Rico',
      genres: ['reggaeton', 'trap latino'],
      userTags: ['puerto rican'],
      album: { title: 'La Vida Es Una', rgMbid: 'b0000011-0000-4000-8000-000000000011', dzId: 2011, year: '2023-03-23', genreId: 197, genre: 'Reggaeton' },
      tracks: [
        { id: 20101, title: 'LALA', dur: 197, isrc: 'USWL12300101', year: 2023 },
        { id: 20102, title: 'Ulala', dur: 194, isrc: 'USWL12300102', year: 2023 },
        { id: 20103, title: 'Aguardiente', dur: 188, isrc: 'USWL12300103', year: 2023 },
      ],
    },
    {
      scene: 'poison_pop',
      name: 'Taylor Swift',
      mbid: 'a0000012-0000-4000-8000-000000000012',
      dzId: 212,
      simTo: 'a0000001-0000-4000-8000-000000000001', // Poisoned Labs/Deezer relation to Bad Bunny!
      type: 'Person',
      beginYear: 1989,
      area: 'United States',
      genres: ['synthpop', 'country pop'],
      userTags: ['pop'],
      album: { title: 'Midnights', rgMbid: 'b0000012-0000-4000-8000-000000000012', dzId: 2012, year: '2022-10-21', genreId: 132, genre: 'Pop' },
      tracks: [
        { id: 20111, title: 'Anti-Hero', dur: 200, isrc: 'USUG12200111', year: 2022 },
        { id: 20112, title: 'Lavender Haze', dur: 202, isrc: 'USUG12200112', year: 2022 },
      ],
    },
    {
      scene: 'untagged_poison',
      name: 'Mystery Ghost Artist',
      mbid: 'a0000013-0000-4000-8000-000000000013',
      dzId: 213,
      simTo: 'a0000001-0000-4000-8000-000000000001', // Untagged related artist — MUST NOT inherit seed tags!
      type: 'Person',
      beginYear: 1993,
      area: null,
      genres: [],
      userTags: [],
      album: { title: 'Ghost LP', rgMbid: 'b0000013-0000-4000-8000-000000000013', dzId: 2013, year: '2023-01-01', genreId: null, genre: null },
      tracks: [
        { id: 20121, title: 'Phantom Track', dur: 180, isrc: 'XXGHO2300121', year: 2023 },
      ],
    },
  ];

  const ALL_ADV = ADV_ARTISTS.concat(ADV_DISCOVERY);
  const byMbid = new Map();
  const byRgMbid = new Map();
  const byRecMbid = new Map();
  const byDzId = new Map();
  const albByDzId = new Map();
  const trkByDzId = new Map();

  for (const a of ALL_ADV) {
    byMbid.set(a.mbid, a);
    byRgMbid.set(a.album.rgMbid, a);
    byDzId.set(String(a.dzId), a);
    albByDzId.set(String(a.album.dzId), a);
    for (const t of a.tracks) {
      const recMbid = `c0000001-0000-4000-8000-${String(t.id).padStart(12, '0')}`;
      t.recMbid = recMbid;
      byRecMbid.set(recMbid, { artist: a, track: t });
      trkByDzId.set(String(t.id), { artist: a, track: t });
    }
  }

  // Build adversarial eclectic cross-genre listening sessions + heavy recent Bad Bunny fatigue
  const listens = [];
  function pushListen(ts, a, t) {
    listens.push({
      listened_at: ts,
      track_metadata: {
        track_name: t.title,
        artist_name: a.name,
        release_name: a.album.title,
        mbid_mapping: {
          recording_mbid: t.recMbid,
          artist_mbids: [a.mbid],
          artists: [{ artist_credit_name: a.name, artist_mbid: a.mbid }],
          release_group_mbid: a.album.rgMbid,
        },
        additional_info: {
          isrc: t.isrc,
          duration_ms: t.dur * 1000,
        },
      },
    });
  }

  // 1. Heavy recent Bad Bunny plays (yesterday/today) -> creates high fatigue on Bad Bunny
  const badBunny = ADV_ARTISTS[0];
  for (let rep = 0; rep < 4; rep++) {
    for (let ti = 0; ti < badBunny.tracks.length; ti++) {
      pushListen(nowSec - 3600 * (rep + 1) - ti * 240, badBunny, badBunny.tracks[ti]);
    }
  }

  // 2. Eclectic cross-genre sessions: Bad Bunny -> TK -> Radiohead -> Cuarteto de Nos -> BTS -> Untagged -> Feid -> Rauw -> Karol G -> Mora
  const eclecticOrder = [
    ADV_ARTISTS[0],  // Bad Bunny
    ADV_ARTISTS[5],  // TK from 凛として時雨
    ADV_ARTISTS[7],  // Radiohead
    ADV_ARTISTS[9],  // El Cuarteto de Nos
    ADV_ARTISTS[11], // BTS
    ADV_ARTISTS[13], // Unknown Bedroom Act (untagged!)
    ADV_ARTISTS[1],  // Feid
    ADV_ARTISTS[2],  // Rauw Alejandro
    ADV_ARTISTS[3],  // Karol G
    ADV_ARTISTS[4],  // Mora
    ADV_ARTISTS[6],  // 凛として時雨
    ADV_ARTISTS[8],  // Muse
    ADV_ARTISTS[10], // Soda Stereo
    ADV_ARTISTS[12], // BLACKPINK
  ];

  for (let s = 1; s <= 5; s++) {
    const baseTs = nowSec - s * 2 * day;
    for (let idx = 0; idx < eclecticOrder.length; idx++) {
      const art = eclecticOrder[idx];
      const trk = art.tracks[s % art.tracks.length];
      pushListen(baseTs + idx * 240, art, trk);
    }
  }

  listens.sort((a, b) => b.listened_at - a.listened_at);

  function dzTrackJson(a, t, pos) {
    const cover = `https://cdn-images.dzcdn.net/images/cover/${a.album.dzId}/1000x1000.jpg`;
    return {
      id: t.id,
      title: t.title,
      title_short: t.title,
      duration: t.dur,
      isrc: t.isrc,
      bpm: a.scene === 'latin_urbano' ? 96 : 132,
      gain: -7.2,
      track_position: pos || 1,
      disk_number: 1,
      rank: 500000,
      explicit_lyrics: false,
      preview: `https://cdns-preview.dzcdn.net/stream/${t.id}.mp3`,
      link: `https://www.deezer.com/track/${t.id}`,
      artist: { id: a.dzId, name: a.name },
      album: {
        id: a.album.dzId,
        title: a.album.title,
        release_date: a.album.year,
        cover_xl: cover,
        cover_big: cover,
        cover_medium: cover,
      },
    };
  }

  function dzAlbumJson(a) {
    const cover = `https://cdn-images.dzcdn.net/images/cover/${a.album.dzId}/1000x1000.jpg`;
    return {
      id: a.album.dzId,
      title: a.album.title,
      artist: { id: a.dzId, name: a.name },
      release_date: a.album.year,
      nb_tracks: a.tracks.length,
      genre_id: a.album.genreId || 0,
      record_type: 'album',
      genres: { data: a.album.genre ? [{ name: a.album.genre }] : [] },
      cover_xl: cover,
      cover_big: cover,
      cover_medium: cover,
      tracks: { data: a.tracks.map((t, i) => dzTrackJson(a, t, i + 1)) },
    };
  }

  function buildLbTagRows(genres, userTags) {
    const rows = [];
    (genres || []).forEach((g, i) => {
      rows.push({
        tag: g,
        count: 25 - i * 3,
        genre_mbid: `99990001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`,
      });
    });
    (userTags || []).forEach((t, i) => {
      rows.push({ tag: t, count: 10 - i });
    });
    return rows;
  }

  const store = new Map();
  let cacheIndexWrites = 0;
  const httpLog = [];
  const logs = [];
  const clock = { hour: 15, offsetMinutes: 300, nowMs };

  const RealDate = Date;
  class MockDate extends RealDate {
    constructor(...args) {
      if (args.length === 0) super(clock.nowMs);
      else super(...args);
    }
    static now() {
      return clock.nowMs;
    }
  }

  function handleHttp(url) {
    const u = new URL(url);
    const host = u.hostname;
    const pathname = u.pathname;

    if (host === 'api.listenbrainz.org') {
      if (pathname.includes('/listen-count')) {
        return { status: 200, body: JSON.stringify({ payload: { count: listens.length } }) };
      }
      if (pathname.endsWith('/listens')) {
        const count = Number(u.searchParams.get('count') || 100);
        const maxTs = u.searchParams.get('max_ts') ? Number(u.searchParams.get('max_ts')) : Infinity;
        const slice = listens.filter((l) => l.listened_at < maxTs).slice(0, count);
        return { status: 200, body: JSON.stringify({ payload: { count: slice.length, listens: slice } }) };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/artists')) {
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              artists: ADV_ARTISTS.map((a, idx) => ({
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: a.scene === 'latin_urbano' ? 80 - idx * 5 : 40 - idx,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/release-groups')) {
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              release_groups: ADV_ARTISTS.map((a, idx) => ({
                release_group_name: a.album.title,
                release_group_mbid: a.album.rgMbid,
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: 40 - idx,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/cf/recommendation/user/')) {
        // Production-realistic CF response: ONLY recording_mbid + score (names resolved via LB bulk recording!)
        const cfEntries = [
          { recording_mbid: ADV_DISCOVERY[0].tracks[0].recMbid, score: 0.96 }, // Myke Towers (genuine Latin Urbano)
          { recording_mbid: ADV_DISCOVERY[1].tracks[0].recMbid, score: 0.95 }, // Taylor Swift (off-genre pop)
          { recording_mbid: ADV_DISCOVERY[2].tracks[0].recMbid, score: 0.94 }, // Mystery Ghost (untagged)
          { recording_mbid: ADV_ARTISTS[11].tracks[0].recMbid, score: 0.93 },  // BTS - 봄날 (K-Pop)
        ];
        return { status: 200, body: JSON.stringify({ payload: { mbids: cfEntries } }) };
      }
      if (pathname === '/1/metadata/recording/' || pathname === '/1/metadata/recording') {
        const ids = (u.searchParams.get('recording_mbids') || '').split(',').filter(Boolean);
        const out = {};
        for (const id of ids) {
          const hit = byRecMbid.get(id.toLowerCase());
          if (!hit) continue;
          const { artist, track } = hit;
          out[id.toLowerCase()] = {
            recording: { name: track.title, length: track.dur * 1000 },
            release: {
              name: artist.album.title,
              year: track.year,
              release_group_mbid: artist.album.rgMbid,
            },
            artist: {
              artists: [
                {
                  artist_mbid: artist.mbid,
                  name: artist.name,
                  area: artist.area,
                  type: artist.type,
                  begin_year: artist.beginYear,
                  rels: { 'free streaming': `https://www.deezer.com/artist/${artist.dzId}` },
                },
              ],
            },
            tag: {
              recording: buildLbTagRows(track.recordingGenres || [], []),
              release_group: buildLbTagRows(track.rgGenres || [], []),
              artist: buildLbTagRows(artist.genres, artist.userTags),
            },
          };
        }
        return { status: 200, body: JSON.stringify(out) };
      }
      if (pathname === '/1/metadata/artist/' || pathname === '/1/metadata/artist') {
        const ids = (u.searchParams.get('artist_mbids') || '').split(',').filter(Boolean);
        const rows = [];
        for (const id of ids) {
          const a = byMbid.get(id.toLowerCase());
          if (!a) continue;
          rows.push({
            artist_mbid: a.mbid,
            name: a.name,
            area: a.area,
            type: a.type,
            begin_year: a.beginYear,
            rels: { 'free streaming': `https://www.deezer.com/artist/${a.dzId}` },
            tag: { artist: buildLbTagRows(a.genres, a.userTags) },
          });
        }
        return { status: 200, body: JSON.stringify(rows) };
      }
      if (pathname === '/1/metadata/release_group/' || pathname === '/1/metadata/release_group') {
        const ids = (u.searchParams.get('release_group_mbids') || '').split(',').filter(Boolean);
        const out = {};
        for (const id of ids) {
          const a = byRgMbid.get(id.toLowerCase());
          if (!a) continue;
          out[id.toLowerCase()] = {
            release_group: { name: a.album.title, type: 'Album', date: a.album.year },
            artist: {
              artists: [
                {
                  artist_mbid: a.mbid,
                  name: a.name,
                  area: a.area,
                  type: a.type,
                  rels: { 'free streaming': `https://www.deezer.com/artist/${a.dzId}` },
                },
              ],
            },
            tag: {
              release_group: buildLbTagRows(a.genres, []),
              artist: buildLbTagRows(a.genres, a.userTags),
            },
          };
        }
        return { status: 200, body: JSON.stringify(out) };
      }
    }

    if (host === 'labs.api.listenbrainz.org') {
      const seeds = u.searchParams.getAll('artist_mbids');
      const rows = [];
      for (const da of ADV_DISCOVERY) {
        if (da.simTo && (seeds.length === 0 || seeds.includes(da.simTo))) {
          rows.push({
            artist_mbid: da.mbid,
            name: da.name,
            score: 90,
            reference_mbid: da.simTo,
          });
        }
      }
      return { status: 200, body: JSON.stringify(rows) };
    }

    if (host === 'musicbrainz.org') {
      const artistMatch = pathname.match(/^\/ws\/2\/artist\/([^/]+)$/);
      if (artistMatch) {
        const a = byMbid.get(artistMatch[1].toLowerCase());
        if (!a) return { status: 404, body: '{}' };
        return {
          status: 200,
          body: JSON.stringify({
            id: a.mbid,
            name: a.name,
            type: a.type,
            area: a.area ? { name: a.area } : undefined,
            'life-span': { begin: String(a.beginYear) },
            genres: a.genres.map((g, i) => ({ name: g, count: 20 - i })),
            tags: a.userTags.map((t, i) => ({ name: t, count: 10 - i })),
          }),
        };
      }
      return { status: 404, body: '{}' };
    }

    if (host === 'api.deezer.com') {
      if (pathname === '/genre') {
        return { status: 200, body: JSON.stringify({ data: DEEZER_GENRES }) };
      }
      const trackMatch = pathname.match(/^\/track\/(\d+)$/);
      if (trackMatch) {
        const hit = trkByDzId.get(trackMatch[1]);
        if (!hit) return { status: 200, body: JSON.stringify({ error: { code: 800 } }) };
        return { status: 200, body: JSON.stringify(dzTrackJson(hit.artist, hit.track, 1)) };
      }
      const albumMatch = pathname.match(/^\/album\/(\d+)$/);
      if (albumMatch) {
        const a = albByDzId.get(albumMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ error: { code: 800 } }) };
        return { status: 200, body: JSON.stringify(dzAlbumJson(a)) };
      }
      const topMatch = pathname.match(/^\/artist\/(\d+)\/top$/);
      if (topMatch) {
        const a = byDzId.get(topMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [] }) };
        // Exclude Bad Bunny's multi-genre track from Deezer top tracks so it comes strictly from recording bulk!
        const list = a.tracks.filter((t) => !t.isMultiGenreOffTrack);
        return { status: 200, body: JSON.stringify({ data: list.map((t, i) => dzTrackJson(a, t, i + 1)) }) };
      }
      const albListMatch = pathname.match(/^\/artist\/(\d+)\/albums$/);
      if (albListMatch) {
        const a = byDzId.get(albListMatch[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [] }) };
        return { status: 200, body: JSON.stringify({ data: [dzAlbumJson(a)] }) };
      }
      const relMatch = pathname.match(/^\/artist\/(\d+)\/related$/);
      if (relMatch) {
        const a = byDzId.get(relMatch[1]);
        if (a && a.dzId === 201) {
          // Return genuine Myke Towers + poison Taylor Swift + untagged Mystery Ghost
          return {
            status: 200,
            body: JSON.stringify({
              data: [
                { id: 211, name: 'Myke Towers', nb_fan: 5000000, nb_album: 8 },
                { id: 212, name: 'Taylor Swift', nb_fan: 20000000, nb_album: 14 },
                { id: 213, name: 'Mystery Ghost Artist', nb_fan: 100, nb_album: 1 },
              ],
            }),
          };
        }
        return { status: 200, body: JSON.stringify({ data: [] }) };
      }
      if (pathname === '/search/artist') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const matches = ALL_ADV.filter((a) => a.name.toLowerCase().includes(q) || q.includes(a.name.toLowerCase()));
        return {
          status: 200,
          body: JSON.stringify({
            data: matches.map((a) => ({ id: a.dzId, name: a.name, nb_fan: 500000, nb_album: 5 })),
          }),
        };
      }
      if (pathname === '/search/track') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const rows = [];
        for (const a of ALL_ADV) {
          for (let i = 0; i < a.tracks.length; i++) {
            const t = a.tracks[i];
            if (q.includes(t.title.toLowerCase()) || q.includes(a.name.toLowerCase())) {
              rows.push(dzTrackJson(a, t, i + 1));
            }
          }
        }
        return { status: 200, body: JSON.stringify({ total: rows.length, data: rows.slice(0, 10) }) };
      }
      if (pathname === '/search/album') {
        const q = (u.searchParams.get('q') || '').toLowerCase();
        const matches = ALL_ADV.filter((a) => q.includes(a.album.title.toLowerCase()) || q.includes(a.name.toLowerCase()));
        return { status: 200, body: JSON.stringify({ data: matches.map((a) => dzAlbumJson(a)) }) };
      }
    }

    return { status: 404, body: '' };
  }

  let registeredExtension = null;
  const sandboxGlobals = {
    Date: MockDate,
    URL,
    URLSearchParams,
    console,
    registerExtension(ext) {
      registeredExtension = ext;
      sandboxGlobals.extension = ext;
    },
    http: {
      get(url, headers) {
        httpLog.push({ method: 'GET', url });
        const res = handleHttp(url, headers || {});
        const status = res.status || 0;
        return {
          status,
          statusCode: status,
          ok: status >= 200 && status < 300,
          url,
          headers: res.headers || {},
          body: typeof res.body === 'string' ? res.body : JSON.stringify(res.body || ''),
        };
      },
    },
    storage: {
      get(key, fallback) {
        if (!store.has(key)) return fallback;
        return JSON.parse(store.get(key));
      },
      set(key, value) {
        if (key === 'mml:cache_index:v1') {
          cacheIndexWrites += 1;
        }
        store.set(key, JSON.stringify(value));
        return true;
      },
      remove(key) {
        return store.delete(key);
      },
    },
    gobackend: {
      getLocalTime() {
        return {
          year: 2026,
          month: 12,
          day: 24,
          hour: clock.hour,
          minute: 0,
          second: 0,
          weekday: 4,
          offsetMinutes: clock.offsetMinutes,
          timezone: 'America/Bogota',
          timestamp: Math.floor(clock.nowMs / 1000),
        };
      },
    },
    log: {
      debug: (...a) => logs.push({ level: 'debug', args: a }),
      info: (...a) => logs.push({ level: 'info', args: a }),
      warn: (...a) => logs.push({ level: 'warn', args: a }),
      error: (...a) => logs.push({ level: 'error', args: a }),
    },
    utils: { sleep: () => true },
  };
  sandboxGlobals.globalThis = sandboxGlobals;

  function loadTarget(target) {
    const context = vm.createContext(sandboxGlobals);
    if (target === 'dist/index.js') {
      const code = fs.readFileSync(DIST_INDEX_PATH, 'utf8');
      vm.runInContext(code, context, { filename: 'dist/index.js' });
    } else {
      const modCache = new Map();
      function loadCjs(absPath) {
        if (modCache.has(absPath)) return modCache.get(absPath).exports;
        const mod = { exports: {} };
        modCache.set(absPath, mod);
        const src = fs.readFileSync(absPath, 'utf8');
        const fn = vm.runInContext(`(function (exports, require, module, __filename, __dirname) {\n${src}\n})`, context, { filename: absPath });
        fn(mod.exports, (spec) => {
          const base = path.resolve(path.dirname(absPath), spec);
          return loadCjs(fs.existsSync(base) && fs.statSync(base).isFile() ? base : `${base}.js`);
        }, mod, absPath, path.dirname(absPath));
        return mod.exports;
      }
      loadCjs(SRC_INDEX_PATH);
    }
    return registeredExtension;
  }

  return {
    loadTarget,
    store,
    httpLog,
    getCacheIndexWrites: () => cacheIndexWrites,
    ALL_ADV,
  };
}

for (const target of ['src/index.js', 'dist/index.js']) {
  test(`[${target}] adversarial e2e: eclectic 5-scene user (Bad Bunny/Feid/Rauw/Karol G/Mora b.1991-1996 + TK + Radiohead + Cuarteto de Nos + BTS + untagged) yields 100% pure mixes, honest eras, intact CJK/Hangul, and pure getRelatedTracks`, () => {
    const sb = createAdversarialSandbox();
    const ext = sb.loadTarget(target);

    const artistToScene = new Map();
    for (const a of sb.ALL_ADV) {
      artistToScene.set(a.name.toLowerCase(), a.scene);
    }

    ext.initialize({
      listenbrainz_username: 'EclecticUser',
      history_limit: '500',
      num_clusters: '4',
      exploration_weight: '0.85',
      cache_ttl_hours: '12',
    });

    const feed = ext.getHomeFeed();
    assertNotPromise(feed, 'adversarial getHomeFeed');
    assert.equal(feed.success, true);

    // Model v2 schema & batched cache index write check
    assert.equal(sb.store.has('mml:model:v2'), true, 'Model must persist under mml:model:v2');
    const savedModel = JSON.parse(sb.store.get('mml:model:v2'));
    assert.equal(savedModel.version, 2, 'Model schema version must be 2');
    assert.ok(
      sb.getCacheIndexWrites() <= 2,
      `Cache index should be batched & flushed once per trainModel, got ${sb.getCacheIndexWrites()} writes`
    );

    // Verify ListenBrainz bulk GETs were utilized (fast enrichment!)
    assert.ok(
      sb.httpLog.some((r) => r.url.includes('/1/metadata/recording/')),
      'Should call ListenBrainz bulk recording metadata'
    );
    assert.ok(
      sb.httpLog.some((r) => r.url.includes('/1/metadata/artist/')),
      'Should call ListenBrainz bulk artist metadata'
    );

    const secClusters = feed.sections.find((s) => s.title === 'Tus Mixes por Clúster');
    assert.ok(secClusters && secClusters.items.length >= 2, 'Expected coherent cluster mixes');

    // 1. Find Reggaeton / Trap Latino mix and verify ZERO off-genre contamination & NO "90s" prefix
    const regItem = secClusters.items.find((item) => /reggaeton|trap latino|urbano/i.test(item.name));
    assert.ok(regItem, `Expected a Reggaeton/Trap Latino mix, got: ${secClusters.items.map((x) => x.name).join(', ')}`);
    assert.equal(
      /\b(?:90s|1990s)\b/i.test(regItem.name),
      false,
      `Modern 2020s Reggaeton/Trap Latino mix MUST NOT have a "90s" prefix from solo artists' birth years! Got: ${regItem.name}`
    );

    const regPlaylist = ext.getPlaylist(regItem.id);
    assert.ok(regPlaylist && regPlaylist.tracks.length >= 4, `Expected >=4 coherent tracks in Reggaeton mix, got ${regPlaylist && regPlaylist.tracks.length}`);

    const allowedLatinUrbano = new Set(['bad bunny', 'feid', 'rauw alejandro', 'karol g', 'mora', 'myke towers']);
    for (const trk of regPlaylist.tracks) {
      assertMornyeTrackSchema(trk, `${target} reggaeton track`);
      const artLower = trk.artists.split(',')[0].trim().toLowerCase();
      assert.equal(
        allowedLatinUrbano.has(artLower),
        true,
        `Off-genre contamination in "${regItem.name}": found "${trk.artists} - ${trk.name}"`
      );
      assert.notEqual(
        trk.name,
        'Otro Atardecer (Indie Acoustic)',
        'Multi-genre artist off-genre recording (indie rock / dream pop) must be gated out of Reggaeton mix'
      );
    }

    // 2. Assert EVERY cluster mix is 100% single-scene pure & zero untagged/poison artists anywhere
    for (const mixItem of secClusters.items) {
      const pl = ext.getPlaylist(mixItem.id);
      assert.ok(pl && pl.tracks.length > 0);
      const scenesInMix = new Set();
      for (const trk of pl.tracks) {
        const artLower = trk.artists.split(',')[0].trim().toLowerCase();
        assert.notEqual(artLower, 'unknown bedroom act', `Untagged artist leaked into "${mixItem.name}"`);
        assert.notEqual(artLower, 'mystery ghost artist', `Untagged related artist leaked into "${mixItem.name}"`);
        assert.notEqual(artLower, 'taylor swift', `Off-genre poison artist leaked into "${mixItem.name}"`);
        // Multi-genre recording 'Otro Atardecer (Indie Acoustic)' has recording/RG genres ['indie rock', 'dream pop']
        const sc =
          trk.name === 'Otro Atardecer (Indie Acoustic)'
            ? 'alt_rock'
            : artistToScene.get(artLower);
        if (sc) scenesInMix.add(sc);
      }
      assert.equal(
        scenesInMix.size,
        1,
        `Cluster mix "${mixItem.name}" mixed multiple incompatible scenes: [${Array.from(scenesInMix).join(', ')}] (${pl.tracks.map((t) => `${t.artists} - ${t.name}`).join(', ')})`
      );
      if (/rock en espa/i.test(mixItem.name)) {
        assert.equal(
          /\b(?:80s|1980s)\b/i.test(mixItem.name),
          false,
          `Rock en Español mix (2006-2022 releases) must not use 1980s formation year: ${mixItem.name}`
        );
      }
    }

    // 3. Assert Unicode CJK/Hangul survival & strict genre purity in getRelatedTracks
    const relBadBunny = ext.getRelatedTracks(
      { id: 'track:dz:20001', deezer_id: '20001', name: 'Tití Me Preguntó', artists: 'Bad Bunny', isrc: 'QMFME2200001' },
      { limit: 10 }
    );
    assert.ok(relBadBunny.length >= 4, `Expected >=4 related tracks for Bad Bunny, got ${relBadBunny.length}`);
    for (const trk of relBadBunny) {
      const artLower = trk.artists.split(',')[0].trim().toLowerCase();
      assert.equal(
        allowedLatinUrbano.has(artLower),
        true,
        `getRelatedTracks(Bad Bunny) leaked off-genre track: "${trk.artists} - ${trk.name}"`
      );
    }

    // BTS with Hangul title "봄날" & umbrella pop/hip hop tags -> strictly K-Pop only!
    const relBts = ext.getRelatedTracks(
      { id: 'track:dz:20091', deezer_id: '20091', name: '봄날', artists: 'BTS', isrc: 'KRA381700091' },
      { limit: 8 }
    );
    assert.ok(relBts.length >= 2, `Expected >=2 K-Pop related tracks for BTS 봄날, got ${relBts.length}`);
    assert.equal(relBts.some((t) => t.name === '봄날'), false, 'Hangul seed track 봄날 must be excluded accurately');
    assert.ok(
      relBts.some((t) => /[\uac00-\ud7af]/.test(t.name)),
      `Expected Hangul track titles preserved intact in BTS related tracks, got: ${relBts.map((t) => t.name).join(', ')}`
    );
    for (const trk of relBts) {
      const artLower = trk.artists.split(',')[0].trim().toLowerCase();
      assert.equal(
        artLower === 'bts' || artLower === 'blackpink',
        true,
        `getRelatedTracks(BTS) leaked non-K-Pop track: "${trk.artists} - ${trk.name}"`
      );
    }

    // TK from 凛として時雨 (Kanji/Kana artist & titles) -> strictly J-Rock only!
    const relTk = ext.getRelatedTracks(
      { id: 'track:dz:20051', deezer_id: '20051', name: 'unravel', artists: 'TK from 凛として時雨', isrc: 'JPU901400051' },
      { limit: 8 }
    );
    assert.ok(relTk.length >= 2, `Expected >=2 J-Rock related tracks for TK, got ${relTk.length}`);
    assert.ok(
      relTk.some((t) => /[\u3040-\u30ff\u4e00-\u9fff]/.test(t.name) || /[\u3040-\u30ff\u4e00-\u9fff]/.test(t.artists)),
      `Expected Japanese Kanji/Kana preserved intact, got: ${relTk.map((t) => `${t.artists} - ${t.name}`).join(', ')}`
    );
    for (const trk of relTk) {
      const artLower = trk.artists.split(',')[0].trim().toLowerCase();
      assert.equal(
        artLower === 'tk from 凛として時雨' || artLower === '凛として時雨',
        true,
        `getRelatedTracks(TK) leaked non-J-Rock track: "${trk.artists} - ${trk.name}"`
      );
    }

    // clearCache wipes everything cleanly
    const clearRes = ext.clearCache();
    assert.equal(clearRes.success, true);
    assert.equal(sb.store.size, 0, 'clearCache() must remove model v2 and all cached entries');
  });
}

test('cold-cache HTTP budget: 120-artist eclectic 4-scene history stays <= 75 Deezer HTTP calls during trainModel', () => {
  const nowSec = Math.floor(Date.UTC(2026, 11, 24, 15, 0, 0) / 1000);
  const nowMs = nowSec * 1000;
  const scenes = [
    { name: 'urbano', genres: ['reggaeton', 'trap latino', 'urbano latino'], dzGenre: 'Reggaeton', dzGenreId: 197, year: '2023-05-01' },
    { name: 'jrock', genres: ['j-rock', 'post-hardcore', 'math rock'], dzGenre: 'Rock', dzGenreId: 152, year: '2016-04-01' },
    { name: 'altrock', genres: ['alternative rock', 'art rock', 'shoegaze'], dzGenre: 'Alternative', dzGenreId: 85, year: '1997-06-01' },
    { name: 'jazz', genres: ['jazz', 'modal jazz', 'cool jazz'], dzGenre: 'Jazz', dzGenreId: 129, year: '1962-03-01' },
  ];

  // Build 120 user artists (30 per scene) + 24 discovery artists (6 per scene)
  const artists = [];
  const byMbid = new Map();
  const byRecMbid = new Map();
  const byRgMbid = new Map();
  const byDzId = new Map();

  for (let i = 0; i < 120; i++) {
    const sc = scenes[i % 4];
    const mbid = `d0000001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`;
    const rgMbid = `d1000001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`;
    const dzId = 5000 + i;
    const tracks = [];
    for (let t = 0; t < 4; t++) {
      const tid = 50000 + i * 10 + t;
      const recMbid = `d2000001-0000-4000-8000-${String(tid).padStart(12, '0')}`;
      tracks.push({ id: tid, title: `Song ${i}-${t}`, dur: 210, isrc: `USX24${String(tid).padStart(7, '0')}`, recMbid });
    }
    const art = {
      name: `Artist ${sc.name} ${i + 1}`,
      mbid,
      rgMbid,
      dzId,
      scene: sc,
      albumTitle: `Album ${sc.name} ${i + 1}`,
      albumDzId: 60000 + i,
      tracks,
    };
    artists.push(art);
    byMbid.set(mbid, art);
    byRgMbid.set(rgMbid, art);
    byDzId.set(String(dzId), art);
    for (const tr of tracks) byRecMbid.set(tr.recMbid, { artist: art, track: tr });
  }

  const discovery = [];
  for (let i = 0; i < 24; i++) {
    const sc = scenes[i % 4];
    const mbid = `e0000001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`;
    const rgMbid = `e1000001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`;
    const dzId = 8000 + i;
    const tracks = [0, 1, 2, 3].map((t) => ({
      id: 80000 + i * 10 + t,
      title: `DiscTrack ${i}-${t}`,
      dur: 205,
      isrc: `USD24${String(80000 + i * 10 + t).padStart(7, '0')}`,
      recMbid: `e2000001-0000-4000-8000-${String(80000 + i * 10 + t).padStart(12, '0')}`,
    }));
    const dArt = {
      name: `Discovery ${sc.name} ${i + 1}`,
      mbid,
      rgMbid,
      dzId,
      scene: sc,
      albumTitle: `DiscAlbum ${sc.name} ${i + 1}`,
      albumDzId: 90000 + i,
      tracks,
    };
    discovery.push(dArt);
    byMbid.set(mbid, dArt);
    byRgMbid.set(rgMbid, dArt);
    byDzId.set(String(dzId), dArt);
    for (const tr of tracks) byRecMbid.set(tr.recMbid, { artist: dArt, track: tr });
  }

  // Build 480 listens across all 120 artists
  const listens = [];
  for (let i = 0; i < 480; i++) {
    const art = artists[i % 120];
    const tr = art.tracks[Math.floor(i / 120) % art.tracks.length];
    listens.push({
      listened_at: nowSec - (i + 1) * 300,
      track_metadata: {
        track_name: tr.title,
        artist_name: art.name,
        release_name: art.albumTitle,
        mbid_mapping: {
          recording_mbid: tr.recMbid,
          artist_mbids: [art.mbid],
          release_group_mbid: art.rgMbid,
        },
      },
    });
  }

  const httpLog = [];
  const store = new Map();
  let registeredExtension = null;

  function dzTrack(a, t) {
    return {
      id: t.id,
      title: t.title,
      duration: t.dur,
      isrc: t.isrc,
      artist: { id: a.dzId, name: a.name },
      album: {
        id: a.albumDzId,
        title: a.albumTitle,
        release_date: a.scene.year,
        cover_xl: `https://cdn-images.dzcdn.net/images/cover/${a.albumDzId}/1000x1000.jpg`,
      },
    };
  }
  function dzAlbum(a) {
    return {
      id: a.albumDzId,
      title: a.albumTitle,
      artist: { id: a.dzId, name: a.name },
      release_date: a.scene.year,
      nb_tracks: a.tracks.length,
      genre_id: a.scene.dzGenreId,
      record_type: 'album',
      genres: { data: [{ name: a.scene.dzGenre }] },
      cover_xl: `https://cdn-images.dzcdn.net/images/cover/${a.albumDzId}/1000x1000.jpg`,
    };
  }
  function lbTags(genres) {
    return genres.map((g, i) => ({
      tag: g,
      count: 20 - i * 3,
      genre_mbid: `88880001-0000-4000-8000-${String(i + 1).padStart(12, '0')}`,
    }));
  }

  function handleHttp(url) {
    const u = new URL(url);
    const { hostname: host, pathname } = u;
    if (host === 'api.listenbrainz.org') {
      if (pathname.endsWith('/listens')) {
        const count = Number(u.searchParams.get('count') || 100);
        const maxTs = u.searchParams.get('max_ts') ? Number(u.searchParams.get('max_ts')) : Infinity;
        const slice = listens.filter((l) => l.listened_at < maxTs).slice(0, count);
        return { status: 200, body: JSON.stringify({ payload: { count: slice.length, listens: slice } }) };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/artists')) {
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              artists: artists.slice(0, 100).map((a, idx) => ({
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: 120 - idx,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/stats/user/') && pathname.endsWith('/release-groups')) {
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              release_groups: artists.slice(0, 60).map((a, idx) => ({
                release_group_name: a.albumTitle,
                release_group_mbid: a.rgMbid,
                artist_name: a.name,
                artist_mbids: [a.mbid],
                listen_count: 80 - idx,
              })),
            },
          }),
        };
      }
      if (pathname.includes('/cf/recommendation/user/')) {
        return {
          status: 200,
          body: JSON.stringify({
            payload: {
              mbids: discovery.slice(0, 20).map((d, i) => ({
                recording_mbid: d.tracks[0].recMbid,
                score: 0.95 - i * 0.02,
              })),
            },
          }),
        };
      }
      if (pathname === '/1/metadata/recording/' || pathname === '/1/metadata/recording') {
        const ids = (u.searchParams.get('recording_mbids') || '').split(',').filter(Boolean);
        const out = {};
        for (const id of ids) {
          const hit = byRecMbid.get(id.toLowerCase());
          if (!hit) continue;
          const { artist, track } = hit;
          out[id.toLowerCase()] = {
            recording: { name: track.title, length: track.dur * 1000 },
            release: { name: artist.albumTitle, year: Number(artist.scene.year.slice(0, 4)), release_group_mbid: artist.rgMbid },
            artist: {
              artists: [{
                artist_mbid: artist.mbid,
                name: artist.name,
                type: 'Group',
                rels: { streaming: `https://www.deezer.com/artist/${artist.dzId}` },
              }],
            },
            tag: { artist: lbTags(artist.scene.genres) },
          };
        }
        return { status: 200, body: JSON.stringify(out) };
      }
      if (pathname === '/1/metadata/artist/' || pathname === '/1/metadata/artist') {
        const ids = (u.searchParams.get('artist_mbids') || '').split(',').filter(Boolean);
        const rows = [];
        for (const id of ids) {
          const a = byMbid.get(id.toLowerCase());
          if (!a) continue;
          rows.push({
            artist_mbid: a.mbid,
            name: a.name,
            type: 'Group',
            rels: { streaming: `https://www.deezer.com/artist/${a.dzId}` },
            tag: { artist: lbTags(a.scene.genres) },
          });
        }
        return { status: 200, body: JSON.stringify(rows) };
      }
      if (pathname === '/1/metadata/release_group/' || pathname === '/1/metadata/release_group') {
        const ids = (u.searchParams.get('release_group_mbids') || '').split(',').filter(Boolean);
        const out = {};
        for (const id of ids) {
          const a = byRgMbid.get(id.toLowerCase());
          if (!a) continue;
          out[id.toLowerCase()] = {
            release_group: { name: a.albumTitle, date: a.scene.year },
            artist: { artists: [{ artist_mbid: a.mbid, name: a.name }] },
            tag: { release_group: lbTags(a.scene.genres) },
          };
        }
        return { status: 200, body: JSON.stringify(out) };
      }
    }
    if (host === 'labs.api.listenbrainz.org') {
      const seed = u.searchParams.get('artist_mbids') || '';
      const seedArt = byMbid.get(seed.toLowerCase());
      if (!seedArt) return { status: 200, body: '[]' };
      const matching = discovery.filter((d) => d.scene.name === seedArt.scene.name).slice(0, 4);
      return {
        status: 200,
        body: JSON.stringify(matching.map((d) => ({ artist_mbid: d.mbid, name: d.name, score: 85, reference_mbid: seedArt.mbid }))),
      };
    }
    if (host === 'api.deezer.com') {
      if (pathname === '/genre') {
        return { status: 200, body: JSON.stringify({ data: scenes.map((s) => ({ id: s.dzGenreId, name: s.dzGenre })) }) };
      }
      const topM = pathname.match(/^\/artist\/(\d+)\/top$/);
      if (topM) {
        const a = byDzId.get(topM[1]);
        return { status: 200, body: JSON.stringify({ data: a ? a.tracks.map((t) => dzTrack(a, t)) : [] }) };
      }
      const albM = pathname.match(/^\/artist\/(\d+)\/albums$/);
      if (albM) {
        const a = byDzId.get(albM[1]);
        return { status: 200, body: JSON.stringify({ data: a ? [dzAlbum(a)] : [] }) };
      }
      const relM = pathname.match(/^\/artist\/(\d+)\/related$/);
      if (relM) {
        const a = byDzId.get(relM[1]);
        if (!a) return { status: 200, body: JSON.stringify({ data: [] }) };
        const matching = discovery.filter((d) => d.scene.name === a.scene.name).slice(0, 4);
        return { status: 200, body: JSON.stringify({ data: matching.map((d) => ({ id: d.dzId, name: d.name, nb_fan: 50000 })) }) };
      }
      // Simulate worst-case search misses (2 HTTP calls per miss) on /search/track and /search/album
      if (pathname === '/search/track' || pathname === '/search/album' || pathname === '/search/artist') {
        return { status: 200, body: JSON.stringify({ data: [] }) };
      }
    }
    return { status: 404, body: '' };
  }

  const RealDate = Date;
  class MockDate extends RealDate {
    constructor(...args) {
      if (args.length === 0) super(nowMs);
      else super(...args);
    }
    static now() { return nowMs; }
  }
  const globals = {
    Date: MockDate,
    URL,
    URLSearchParams,
    console,
    registerExtension(ext) { registeredExtension = ext; },
    http: {
      get(url) {
        httpLog.push({ url });
        const r = handleHttp(url);
        return { status: r.status, statusCode: r.status, ok: r.status >= 200 && r.status < 300, url, headers: {}, body: r.body };
      },
    },
    storage: {
      get(k, fb) { return store.has(k) ? JSON.parse(store.get(k)) : fb; },
      set(k, v) { store.set(k, JSON.stringify(v)); return true; },
      remove(k) { return store.delete(k); },
    },
    gobackend: {
      getLocalTime: () => ({ year: 2026, month: 12, day: 24, hour: 15, minute: 0, second: 0, weekday: 4, offsetMinutes: 300, timezone: 'America/Bogota', timestamp: nowSec }),
    },
    log: { debug: () => {}, info: () => {}, warn: () => {}, error: () => {} },
    utils: { sleep: () => true },
  };
  globals.globalThis = globals;

  const ctx = vm.createContext(globals);
  const modCache = new Map();
  function loadCjs(absPath) {
    if (modCache.has(absPath)) return modCache.get(absPath).exports;
    const mod = { exports: {} };
    modCache.set(absPath, mod);
    const fn = vm.runInContext(`(function (exports, require, module, __filename, __dirname) {\n${fs.readFileSync(absPath, 'utf8')}\n})`, ctx, { filename: absPath });
    fn(mod.exports, (spec) => {
      const base = path.resolve(path.dirname(absPath), spec);
      return loadCjs(fs.existsSync(base) && fs.statSync(base).isFile() ? base : `${base}.js`);
    }, mod, absPath, path.dirname(absPath));
    return mod.exports;
  }
  loadCjs(SRC_INDEX_PATH);
  const ext = registeredExtension;
  ext.initialize({ listenbrainz_username: 'Big120User', history_limit: '500', num_clusters: '4', exploration_weight: '0.4', cache_ttl_hours: '12' });

  const feed = ext.getHomeFeed();
  assert.equal(feed.success, true);
  assert.equal(feed.sections.length, 4);

  const dzCalls = httpLog.filter((r) => new URL(r.url).hostname === 'api.deezer.com');
  const mbCalls = httpLog.filter((r) => new URL(r.url).hostname === 'musicbrainz.org');
  assert.ok(
    dzCalls.length <= 75,
    `Cold-cache 120-artist trainModel MUST stay <= 75 Deezer HTTP calls, got ${dzCalls.length}`
  );
  assert.ok(
    mbCalls.length <= 14,
    `Cold-cache 120-artist trainModel MUST respect MusicBrainz budget <= 14, got ${mbCalls.length}`
  );
});


