'use strict';

/**
 * Mornye ML Mixes — 100% embedded synchronous JavaScript ML metadata provider
 * for Mornye's QuickJS runtime (ES2020, zero external dependencies).
 *
 * Trains a local taste model on a user's public ListenBrainz history enriched
 * with MusicBrainz tags/eras, ListenBrainz Labs similar artists, Cover Art
 * Archive, and Deezer catalog metadata to generate:
 *   1. Circadian "Mix para este momento"
 *   2. Spherical K-Means cluster mixes ("Tus Mixes por Clúster")
 *   3. Weekly album recommendations ("Álbumes recomendados para tu semana")
 *   4. Deep discovery albums ("Descubrimiento profundo de álbumes")
 *   5. Related tracks ("getRelatedTracks")
 */

const vectors = require('./ml/vectors');
const sessions = require('./ml/sessions');
const kmeans = require('./ml/kmeans');
const scorer = require('./ml/scorer');
const mmr = require('./ml/mmr');
const sequencer = require('./ml/sequencer');

const listenbrainz = require('./providers/listenbrainz');
const musicbrainz = require('./providers/musicbrainz');
const deezer = require('./providers/deezer');

const EXTENSION_ID = 'mornye-ml-mixes';
const EXTENSION_DISPLAY_NAME = 'Mornye ML Mixes';
const MODEL_SCHEMA_VERSION = 1;

const STORAGE_MODEL_KEY = 'mml:model:v1';
const STORAGE_CACHE_INDEX_KEY = 'mml:cache_index:v1';
const STORAGE_CACHE_PREFIX = 'mml:c:';

const MAX_TRACKED_CACHE_KEYS = 400;
const TRACKS_PER_MIX = 22;
const ALBUMS_PER_SHELF = 10;
const SECONDS_PER_DAY = 86400;

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const DEFAULT_SETTINGS = Object.freeze({
  listenbrainz_username: '',
  history_limit: 500,
  num_clusters: 4,
  exploration_weight: 0.4,
  cache_ttl_hours: 12,
});

const CIRCADIAN_SLOT_META = Object.freeze({
  morning: {
    name: 'Mix de Mañana',
    subtitle: 'Energía y sonidos que sueles elegir por la mañana',
  },
  afternoon: {
    name: 'Mix de Tarde',
    subtitle: 'Ritmo equilibrado para tu tarde según tu historial',
  },
  evening: {
    name: 'Mix de Noche',
    subtitle: 'Atmósfera curada para cerrar el día',
  },
  late_night: {
    name: 'Mix de Madrugada',
    subtitle: 'Selección inmersiva para sesiones nocturnas',
  },
});

// ---------------------------------------------------------------------------
// Settings & General Utilities
// ---------------------------------------------------------------------------

function clamp(val, min, max) {
  if (!Number.isFinite(val)) {
    return min;
  }
  if (val < min) {
    return min;
  }
  if (val > max) {
    return max;
  }
  return val;
}

function cleanString(val) {
  if (typeof val !== 'string') {
    return '';
  }
  return val.trim();
}

function isUuid(val) {
  return typeof val === 'string' && UUID_RE.test(val.trim());
}

function slugify(str) {
  const norm = deezer.normalizeText(str || '');
  if (!norm) {
    return 'item';
  }
  return norm.replace(/\s+/g, '-').slice(0, 64);
}

function parseSettings(rawConfig, baseSettings) {
  const base = baseSettings || DEFAULT_SETTINGS;
  const cfg = rawConfig && typeof rawConfig === 'object' ? rawConfig : {};

  const username =
    cfg.listenbrainz_username !== undefined
      ? cleanString(String(cfg.listenbrainz_username || ''))
      : cleanString(String(base.listenbrainz_username || ''));

  const rawHistory =
    cfg.history_limit !== undefined ? Number(cfg.history_limit) : Number(base.history_limit);
  const history_limit = clamp(
    Number.isFinite(rawHistory) ? Math.round(rawHistory) : DEFAULT_SETTINGS.history_limit,
    50,
    2000
  );

  const rawClusters =
    cfg.num_clusters !== undefined ? Number(cfg.num_clusters) : Number(base.num_clusters);
  const num_clusters = clamp(
    Number.isFinite(rawClusters) ? Math.round(rawClusters) : DEFAULT_SETTINGS.num_clusters,
    2,
    8
  );

  const rawExploration =
    cfg.exploration_weight !== undefined
      ? Number(cfg.exploration_weight)
      : Number(base.exploration_weight);
  const exploration_weight = clamp(
    Number.isFinite(rawExploration) ? rawExploration : DEFAULT_SETTINGS.exploration_weight,
    0.05,
    0.95
  );

  const rawTtl =
    cfg.cache_ttl_hours !== undefined ? Number(cfg.cache_ttl_hours) : Number(base.cache_ttl_hours);
  const cache_ttl_hours = clamp(
    Number.isFinite(rawTtl) ? rawTtl : DEFAULT_SETTINGS.cache_ttl_hours,
    1,
    168
  );

  return {
    listenbrainz_username: username,
    history_limit: history_limit,
    num_clusters: num_clusters,
    exploration_weight: exploration_weight,
    cache_ttl_hours: cache_ttl_hours,
  };
}

function buildSettingsSignature(settings) {
  return [
    String(settings.listenbrainz_username || '').toLowerCase(),
    String(settings.history_limit),
    String(settings.num_clusters),
    String(settings.exploration_weight),
  ].join('|');
}

function getSpanishGreeting(hour) {
  const h = Number.isFinite(hour) ? ((Math.floor(hour) % 24) + 24) % 24 : 14;
  if (h >= 5 && h <= 11) {
    return 'Buenos días';
  }
  if (h >= 12 && h <= 17) {
    return 'Buenas tardes';
  }
  if (h >= 18 && h <= 22) {
    return 'Buenas noches';
  }
  return 'Madrugada musical';
}

function pruneVector(vec, maxEntries) {
  if (!vec || typeof vec !== 'object') {
    return {};
  }
  const keys = Object.keys(vec);
  if (keys.length <= maxEntries) {
    const copy = {};
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i];
      const v = vec[k];
      if (Number.isFinite(v) && v !== 0) {
        copy[k] = Math.round(v * 10000) / 10000;
      }
    }
    return copy;
  }
  const pairs = [];
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    const v = vec[k];
    if (Number.isFinite(v) && v !== 0) {
      pairs.push([k, v]);
    }
  }
  pairs.sort(function (a, b) {
    return Math.abs(b[1]) - Math.abs(a[1]);
  });
  const out = {};
  const limit = Math.min(maxEntries, pairs.length);
  for (let i = 0; i < limit; i += 1) {
    out[pairs[i][0]] = Math.round(pairs[i][1] * 10000) / 10000;
  }
  return vectors.l2Normalize(out);
}

// ---------------------------------------------------------------------------
// Synchronous Host Adapter (Mornye QuickJS Globals + Test Overrides)
// ---------------------------------------------------------------------------

function createHostContext(overrides) {
  const opts = overrides && typeof overrides === 'object' ? overrides : {};
  const fallbackStore = new Map();

  // Logger
  const logger = (function resolveLogger() {
    if (opts.log && typeof opts.log === 'object') {
      return {
        debug: typeof opts.log.debug === 'function' ? opts.log.debug.bind(opts.log) : function () {},
        info: typeof opts.log.info === 'function' ? opts.log.info.bind(opts.log) : function () {},
        warn: typeof opts.log.warn === 'function' ? opts.log.warn.bind(opts.log) : function () {},
        error: typeof opts.log.error === 'function' ? opts.log.error.bind(opts.log) : function () {},
      };
    }
    if (typeof log !== 'undefined' && log && typeof log === 'object') {
      return {
        debug: typeof log.debug === 'function' ? function (m) { log.debug(m); } : function () {},
        info: typeof log.info === 'function' ? function (m) { log.info(m); } : function () {},
        warn: typeof log.warn === 'function' ? function (m) { log.warn(m); } : function () {},
        error: typeof log.error === 'function' ? function (m) { log.error(m); } : function () {},
      };
    }
    return {
      debug: function () {},
      info: function () {},
      warn: function () {},
      error: function () {},
    };
  })();

  // Synchronous sleep
  function sleep(ms) {
    const duration = clamp(Number(ms) || 0, 0, 10000);
    if (duration <= 0) {
      return;
    }
    if (typeof opts.sleep === 'function') {
      opts.sleep(duration);
      return;
    }
    if (typeof utils !== 'undefined' && utils && typeof utils.sleep === 'function') {
      try {
        utils.sleep(duration);
      } catch (_) {
        // Ignore sleep errors
      }
    }
  }

  // Local time adapter (honors Mornye gobackend.getLocalTime() offsetMinutes sign convention)
  function getLocalTime() {
    let lt = null;
    if (typeof opts.getLocalTime === 'function') {
      try {
        lt = opts.getLocalTime();
      } catch (_) {
        lt = null;
      }
    } else if (
      typeof gobackend !== 'undefined' &&
      gobackend &&
      typeof gobackend.getLocalTime === 'function'
    ) {
      try {
        lt = gobackend.getLocalTime();
      } catch (_) {
        lt = null;
      }
    }

    if (lt && typeof lt === 'object' && Number.isFinite(Number(lt.hour))) {
      const hour = ((Math.floor(Number(lt.hour)) % 24) + 24) % 24;
      // Mornye clock.rs: offsetMinutes = -(utcOffset / 60).
      // sessions.buildCircadianProfile expects signed UTC offset (+60 for UTC+1, -300 for UTC-5).
      const rawOffset = Number(lt.offsetMinutes);
      const tzOffsetMinutes = Number.isFinite(rawOffset) ? -rawOffset : 0;
      const rawTs = Number(lt.timestamp);
      const timestamp =
        Number.isFinite(rawTs) && rawTs > 0
          ? (rawTs > 1e12 ? Math.floor(rawTs / 1000) : Math.floor(rawTs))
          : Math.floor(Date.now() / 1000);
      return {
        hour: hour,
        tzOffsetMinutes: tzOffsetMinutes,
        timestamp: timestamp,
      };
    }

    const now = new Date();
    return {
      hour: now.getHours(),
      tzOffsetMinutes: -now.getTimezoneOffset(),
      timestamp: Math.floor(now.getTime() / 1000),
    };
  }

  // Storage adapter
  function getStorageBackend() {
    if (opts.storage && typeof opts.storage === 'object') {
      return opts.storage;
    }
    if (typeof storage !== 'undefined' && storage && typeof storage.get === 'function') {
      return storage;
    }
    return null;
  }

  function storageGet(key) {
    const backend = getStorageBackend();
    if (backend) {
      try {
        const val = backend.get(key);
        if (val === undefined || val === null) {
          return undefined;
        }
        if (typeof val === 'string') {
          const trimmed = val.trim();
          if (trimmed.charAt(0) === '{' || trimmed.charAt(0) === '[') {
            try {
              return JSON.parse(trimmed);
            } catch (_) {
              return val;
            }
          }
        }
        return val;
      } catch (err) {
        logger.warn('[storage] get failed for ' + key + ': ' + String(err && err.message ? err.message : err));
        return undefined;
      }
    }
    return fallbackStore.has(key) ? fallbackStore.get(key) : undefined;
  }

  function storageSet(key, value) {
    const backend = getStorageBackend();
    if (backend) {
      try {
        backend.set(key, value);
        return true;
      } catch (err) {
        logger.warn('[storage] set failed for ' + key + ': ' + String(err && err.message ? err.message : err));
        return false;
      }
    }
    fallbackStore.set(key, value);
    return true;
  }

  function storageRemove(key) {
    const backend = getStorageBackend();
    if (backend && typeof backend.remove === 'function') {
      try {
        backend.remove(key);
        return true;
      } catch (err) {
        logger.warn('[storage] remove failed for ' + key + ': ' + String(err && err.message ? err.message : err));
        return false;
      }
    }
    fallbackStore.delete(key);
    return true;
  }

  // Tracked TTL cache layered over Mornye storage
  let cacheIndex = null;

  function loadCacheIndex() {
    if (Array.isArray(cacheIndex)) {
      return cacheIndex;
    }
    const stored = storageGet(STORAGE_CACHE_INDEX_KEY);
    if (Array.isArray(stored)) {
      cacheIndex = stored.filter(function (k) {
        return typeof k === 'string' && k.length > 0;
      });
    } else {
      cacheIndex = [];
    }
    return cacheIndex;
  }

  function saveCacheIndex(list) {
    cacheIndex = list;
    storageSet(STORAGE_CACHE_INDEX_KEY, list);
  }

  function trackCacheKey(key) {
    const idx = loadCacheIndex();
    const pos = idx.indexOf(key);
    if (pos !== -1) {
      idx.splice(pos, 1);
    }
    idx.push(key);
    while (idx.length > MAX_TRACKED_CACHE_KEYS) {
      const oldest = idx.shift();
      if (oldest) {
        storageRemove(STORAGE_CACHE_PREFIX + oldest);
      }
    }
    saveCacheIndex(idx);
  }

  function untrackCacheKey(key) {
    const idx = loadCacheIndex();
    const pos = idx.indexOf(key);
    if (pos !== -1) {
      idx.splice(pos, 1);
      saveCacheIndex(idx);
    }
  }

  function cacheGet(key) {
    if (typeof opts.cacheGet === 'function') {
      return opts.cacheGet(key);
    }
    if (typeof key !== 'string' || !key) {
      return undefined;
    }
    const entry = storageGet(STORAGE_CACHE_PREFIX + key);
    if (!entry || typeof entry !== 'object') {
      return undefined;
    }
    if (Number.isFinite(entry.__exp) && Date.now() > entry.__exp) {
      storageRemove(STORAGE_CACHE_PREFIX + key);
      untrackCacheKey(key);
      return undefined;
    }
    return entry.v;
  }

  function cacheSet(key, value, ttlSec) {
    if (typeof opts.cacheSet === 'function') {
      opts.cacheSet(key, value, ttlSec);
      return;
    }
    if (typeof key !== 'string' || !key) {
      return;
    }
    const ttl = Number(ttlSec);
    if (!Number.isFinite(ttl) || ttl <= 0) {
      return;
    }
    const stored = storageSet(STORAGE_CACHE_PREFIX + key, {
      __exp: Date.now() + Math.round(ttl * 1000),
      v: value,
    });
    if (stored) {
      trackCacheKey(key);
    }
  }

  function clearAllCache() {
    const idx = loadCacheIndex().slice();
    for (let i = 0; i < idx.length; i += 1) {
      storageRemove(STORAGE_CACHE_PREFIX + idx[i]);
    }
    cacheIndex = [];
    storageRemove(STORAGE_CACHE_INDEX_KEY);
    storageRemove(STORAGE_MODEL_KEY);
    if (!getStorageBackend()) {
      fallbackStore.clear();
    }
    return idx.length;
  }

  // Synchronous HTTP GET adapter
  function httpGet(url, headers) {
    if (typeof opts.httpGet === 'function') {
      return opts.httpGet(url, headers || {});
    }

    if (typeof http !== 'undefined' && http && typeof http.get === 'function') {
      const res = http.get(url, headers || {});
      if (!res || typeof res !== 'object') {
        return { status: 0, statusCode: 0, ok: false, url: url, headers: {}, body: '', error: 'Empty HTTP response' };
      }
      if (res.error && res.status === undefined && res.statusCode === undefined) {
        return {
          status: 0,
          statusCode: 0,
          ok: false,
          url: url,
          headers: {},
          body: '',
          error: String(res.error),
        };
      }
      const status = Number.isFinite(res.status)
        ? res.status
        : (Number.isFinite(res.statusCode) ? res.statusCode : 0);
      return {
        status: status,
        statusCode: status,
        ok: typeof res.ok === 'boolean' ? res.ok : (status >= 200 && status < 300),
        url: res.url || url,
        headers: res.headers && typeof res.headers === 'object' ? res.headers : {},
        body: typeof res.body === 'string' ? res.body : '',
      };
    }

    if (typeof fetch === 'function') {
      const res = fetch(url, { method: 'GET', headers: headers || {} });
      if (!res || typeof res !== 'object') {
        return { status: 0, statusCode: 0, ok: false, url: url, headers: {}, body: '', error: 'Empty fetch response' };
      }
      const status = Number.isFinite(res.status) ? res.status : 0;
      const body = typeof res.text === 'function' ? String(res.text() || '') : '';
      return {
        status: status,
        statusCode: status,
        ok: Boolean(res.ok),
        url: res.url || url,
        headers: res.headers && typeof res.headers === 'object' ? res.headers : {},
        body: body,
        error: res.error ? String(res.error) : undefined,
      };
    }

    return {
      status: 0,
      statusCode: 0,
      ok: false,
      url: url,
      headers: {},
      body: '',
      error: 'No synchronous HTTP client available in runtime',
    };
  }

  return {
    httpGet: httpGet,
    cacheGet: cacheGet,
    cacheSet: cacheSet,
    storageGet: storageGet,
    storageSet: storageSet,
    storageRemove: storageRemove,
    clearAllCache: clearAllCache,
    getLocalTime: getLocalTime,
    log: logger,
    sleep: sleep,
  };
}

// ---------------------------------------------------------------------------
// Mornye Schema Converters (Strict Compliance with provider.js / provider_metadata.rs)
// ---------------------------------------------------------------------------

function coerceArtistsString(raw) {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return trimmed || 'Artista desconocido';
  }
  if (Array.isArray(raw)) {
    const parts = [];
    for (let i = 0; i < raw.length; i += 1) {
      const item = raw[i];
      if (typeof item === 'string' && item.trim()) {
        parts.push(item.trim());
      } else if (item && typeof item === 'object' && typeof item.name === 'string' && item.name.trim()) {
        parts.push(item.name.trim());
      }
    }
    if (parts.length > 0) {
      return parts.join(', ');
    }
  }
  return 'Artista desconocido';
}

function makeTrackId(raw) {
  if (raw && typeof raw.id === 'string' && raw.id.trim()) {
    return raw.id.trim();
  }
  const dzId = cleanString(String((raw && (raw.deezer_id || raw.deezerId)) || ''));
  if (/^\d+$/.test(dzId)) {
    return 'track:dz:' + dzId;
  }
  const recMbid = cleanString(String((raw && (raw.recordingMbid || raw.recording_mbid)) || ''));
  if (isUuid(recMbid)) {
    return 'track:mb:' + recMbid.toLowerCase();
  }
  const artist = coerceArtistsString(raw && (raw.artists || raw.artistName || raw.artist));
  const title = cleanString(String((raw && (raw.name || raw.title || raw.trackName)) || 'track'));
  return 'track:key:' + slugify(artist) + ':' + slugify(title);
}

function makeAlbumId(raw) {
  if (raw && typeof raw.id === 'string' && raw.id.trim()) {
    return raw.id.trim();
  }
  const dzId = cleanString(String((raw && (raw.deezer_id || raw.deezerId || raw.albumId)) || ''));
  if (/^\d+$/.test(dzId)) {
    return 'album:dz:' + dzId;
  }
  const rgMbid = cleanString(String((raw && (raw.releaseGroupMbid || raw.release_group_mbid)) || ''));
  if (isUuid(rgMbid)) {
    return 'album:mb:' + rgMbid.toLowerCase();
  }
  const artist = coerceArtistsString(raw && (raw.artists || raw.artistName || raw.artist));
  const title = cleanString(String((raw && (raw.name || raw.title || raw.releaseGroupName || raw.releaseName)) || 'album'));
  return 'album:key:' + slugify(artist) + ':' + slugify(title);
}

function toMornyeTrack(raw, fallbackTrackNumber) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const dzId = cleanString(String(src.deezer_id || src.deezerId || ''));
  const validDzId = /^\d+$/.test(dzId) ? dzId : '';
  const name = cleanString(String(src.name || src.title || src.trackName || '')) || 'Pista sin título';
  const artists = coerceArtistsString(src.artists || src.artistName || src.artist);
  const albumName = cleanString(String(src.album_name || src.albumName || src.albumTitle || src.releaseName || src.album || ''));
  let durationMs = 0;
  if (Number.isFinite(Number(src.duration_ms)) && Number(src.duration_ms) > 0) {
    durationMs = Math.round(Number(src.duration_ms));
  } else if (Number.isFinite(Number(src.durationMs)) && Number(src.durationMs) > 0) {
    durationMs = Math.round(Number(src.durationMs));
  } else if (Number.isFinite(Number(src.durationSec)) && Number(src.durationSec) > 0) {
    durationMs = Math.round(Number(src.durationSec) * 1000);
  } else if (Number.isFinite(Number(src.duration)) && Number(src.duration) > 0) {
    const d = Number(src.duration);
    durationMs = d > 10000 ? Math.round(d) : Math.round(d * 1000);
  }

  const coverUrl = cleanString(
    String(src.cover_url || src.coverUrl || src.coverXl || src.coverBig || src.cover || '')
  );
  const isrc = cleanString(String(src.isrc || ''));
  const releaseDate = cleanString(String(src.release_date || src.releaseDate || ''));
  const rawTrackNum = Number(src.track_number || src.trackNumber);
  const trackNumber =
    Number.isFinite(rawTrackNum) && rawTrackNum > 0
      ? Math.floor(rawTrackNum)
      : (Number.isFinite(fallbackTrackNumber) && fallbackTrackNumber > 0 ? Math.floor(fallbackTrackNumber) : 0);
  const rawDiscNum = Number(src.disc_number || src.discNumber);
  const discNumber = Number.isFinite(rawDiscNum) && rawDiscNum > 0 ? Math.floor(rawDiscNum) : 1;

  const track = {
    id: makeTrackId(Object.assign({}, src, { deezer_id: validDzId, name: name, artists: artists })),
    name: name,
    artists: artists,
    album_name: albumName,
    duration_ms: durationMs,
    cover_url: coverUrl,
    track_number: trackNumber,
    disc_number: discNumber,
    isrc: isrc,
    release_date: releaseDate,
    explicit: Boolean(src.explicit),
    item_type: 'track',
    provider_id: EXTENSION_ID,
  };

  if (validDzId) {
    track.deezer_id = validDzId;
    track.external_urls = 'https://www.deezer.com/track/' + validDzId;
  } else if (typeof src.external_urls === 'string' && src.external_urls.trim()) {
    track.external_urls = src.external_urls.trim();
  } else if (typeof src.link === 'string' && src.link.trim()) {
    track.external_urls = src.link.trim();
  }

  const albumId = cleanString(String(src.album_id || src.albumId || ''));
  if (albumId) {
    track.album_id = /^\d+$/.test(albumId) ? 'album:dz:' + albumId : albumId;
  }
  const artistId = cleanString(String(src.artist_id || src.artistId || ''));
  if (artistId) {
    track.artist_id = artistId;
  }
  const previewUrl = cleanString(String(src.preview_url || src.previewUrl || ''));
  if (previewUrl) {
    track.preview_url = previewUrl;
  }
  const genre = cleanString(String(src.genre || ''));
  if (genre) {
    track.genre = genre;
  }

  return track;
}

function toMornyeAlbum(raw, rawTracks) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const trackList = Array.isArray(rawTracks)
    ? rawTracks.map(function (t, i) {
        return toMornyeTrack(
          Object.assign(
            {
              album_name: src.name || src.title || '',
              cover_url: src.cover_url || src.coverUrl || '',
              release_date: src.release_date || src.releaseDate || '',
              artists: src.artists || src.artistName || src.artist || '',
            },
            t
          ),
          i + 1
        );
      })
    : [];

  const coverUrl =
    cleanString(String(src.cover_url || src.coverUrl || src.coverXl || src.coverBig || src.cover || '')) ||
    (trackList.length > 0 ? trackList[0].cover_url : '');

  const album = {
    id: makeAlbumId(src),
    name: cleanString(String(src.name || src.title || src.releaseGroupName || src.releaseName || '')) || 'Álbum sin título',
    artists: coerceArtistsString(src.artists || src.artistName || src.artist),
    cover_url: coverUrl,
    release_date: cleanString(String(src.release_date || src.releaseDate || '')),
    total_tracks: trackList.length > 0 ? trackList.length : (Number(src.total_tracks || src.trackCount) || 0),
    album_type: cleanString(String(src.album_type || src.recordType || src.primaryType || 'album')).toLowerCase() || 'album',
    provider_id: EXTENSION_ID,
    tracks: trackList,
  };

  if (src.artist_id || src.artistId) {
    album.artist_id = String(src.artist_id || src.artistId);
  }
  if (src.description) {
    album.description = cleanString(String(src.description));
  }
  return album;
}

function toMornyePlaylist(meta, rawTracks) {
  const src = meta && typeof meta === 'object' ? meta : {};
  const trackList = Array.isArray(rawTracks)
    ? rawTracks.map(function (t, i) {
        return toMornyeTrack(t, i + 1);
      })
    : [];

  let coverUrl = cleanString(String(src.cover_url || src.coverUrl || ''));
  if (!coverUrl) {
    for (let i = 0; i < trackList.length; i += 1) {
      if (trackList[i].cover_url) {
        coverUrl = trackList[i].cover_url;
        break;
      }
    }
  }

  return {
    id: cleanString(String(src.id || 'mix:0')),
    name: cleanString(String(src.name || 'Mix ML')),
    // Mornye provider_metadata.rs maps `artists` -> playlist_info.owner.name
    artists: EXTENSION_DISPLAY_NAME,
    cover_url: coverUrl,
    total_tracks: trackList.length,
    description: cleanString(String(src.description || '')),
    provider_id: EXTENSION_ID,
    tracks: trackList,
  };
}

function toHomeFeedItem(item) {
  const type = item.type || 'playlist';
  const id = cleanString(String(item.id || ''));
  const out = {
    id: id,
    uri: EXTENSION_ID + ':' + type + ':' + id,
    type: type,
    name: cleanString(String(item.name || '')),
    artists: coerceArtistsString(item.artists),
    description: cleanString(String(item.description || '')),
    cover_url: cleanString(String(item.cover_url || '')),
    provider_id: EXTENSION_ID,
  };
  if (item.release_date) {
    out.release_date = cleanString(String(item.release_date));
  }
  if (item.featured_cover_url) {
    out.featured_cover_url = cleanString(String(item.featured_cover_url));
  }
  if (item.heading) {
    out.heading = cleanString(String(item.heading));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Canonical Entity Key Registry (Aligns MBIDs & Names Across Sources)
// ---------------------------------------------------------------------------

function createKeyRegistry() {
  const artistNameToKey = Object.create(null);
  const artistKeyToName = Object.create(null);
  const artistKeyToMbid = Object.create(null);
  const albumNameToKey = Object.create(null);

  function registerArtist(name, mbid) {
    const cleanName = cleanString(name || '');
    const normName = deezer.normalizeArtist(cleanName);
    const cleanMbid = isUuid(mbid) ? mbid.trim().toLowerCase() : '';

    let key = null;
    if (cleanMbid) {
      key = cleanMbid;
      if (normName && !artistNameToKey[normName]) {
        artistNameToKey[normName] = key;
      }
      artistKeyToMbid[key] = cleanMbid;
    } else if (normName && artistNameToKey[normName]) {
      key = artistNameToKey[normName];
    } else if (normName) {
      key = 'name:' + normName;
      artistNameToKey[normName] = key;
    }

    if (key && cleanName && !artistKeyToName[key]) {
      artistKeyToName[key] = cleanName;
    }
    return key;
  }

  function resolveArtistKey(item) {
    if (!item || typeof item !== 'object') {
      return null;
    }
    const mbid =
      item.artistMbid ||
      item.artist_mbid ||
      (Array.isArray(item.artistMbids) && item.artistMbids.length > 0 ? item.artistMbids[0] : null);
    const name =
      item.artistName ||
      item.artist_name ||
      item.artist ||
      (typeof item.artists === 'string' ? item.artists.split(',')[0] : '');
    return registerArtist(name, mbid);
  }

  function registerAlbum(title, artistKey, releaseGroupMbid) {
    const cleanTitle = cleanString(title || '');
    const normTitle = deezer.normalizeTitle(cleanTitle);
    const cleanMbid = isUuid(releaseGroupMbid) ? releaseGroupMbid.trim().toLowerCase() : '';
    const pairKey = (artistKey || 'unknown') + '::' + normTitle;

    if (cleanMbid) {
      if (normTitle && !albumNameToKey[pairKey]) {
        albumNameToKey[pairKey] = cleanMbid;
      }
      return cleanMbid;
    }
    if (normTitle && albumNameToKey[pairKey]) {
      return albumNameToKey[pairKey];
    }
    if (normTitle) {
      const key = 'alb:' + pairKey;
      albumNameToKey[pairKey] = key;
      return key;
    }
    return null;
  }

  function resolveAlbumKey(item) {
    if (!item || typeof item !== 'object') {
      return null;
    }
    const artistKey = resolveArtistKey(item);
    const rgMbid = item.releaseGroupMbid || item.release_group_mbid || null;
    const title = item.releaseGroupName || item.releaseName || item.album_name || item.albumName || item.albumTitle || item.title || item.name || '';
    return registerAlbum(title, artistKey, rgMbid);
  }

  function resolveTrackKey(item) {
    if (!item || typeof item !== 'object') {
      return null;
    }
    const recMbid = item.recordingMbid || item.recording_mbid || '';
    if (isUuid(recMbid)) {
      return recMbid.trim().toLowerCase();
    }
    const artistKey = resolveArtistKey(item) || 'unknown';
    const normTitle = deezer.normalizeTitle(item.trackName || item.title || item.name || '');
    if (!normTitle) {
      return null;
    }
    return 'trk:' + artistKey + '::' + normTitle;
  }

  return {
    registerArtist: registerArtist,
    resolveArtistKey: resolveArtistKey,
    registerAlbum: registerAlbum,
    resolveAlbumKey: resolveAlbumKey,
    resolveTrackKey: resolveTrackKey,
    artistNameToKey: artistNameToKey,
    artistKeyToName: artistKeyToName,
    artistKeyToMbid: artistKeyToMbid,
  };
}

// ---------------------------------------------------------------------------
// Full Embedded ML Training Pipeline
// ---------------------------------------------------------------------------

function formatTagsForDescription(topTags, discoveryPct) {
  const labels = [];
  const seen = new Set();
  if (Array.isArray(topTags)) {
    for (let i = 0; i < topTags.length && labels.length < 3; i += 1) {
      const formatted = kmeans.formatTagLabel(topTags[i]);
      if (formatted && !seen.has(formatted.toLowerCase())) {
        seen.add(formatted.toLowerCase());
        labels.push(formatted);
      }
    }
  }
  const parts = labels.slice(0, 2);
  if (Number.isFinite(discoveryPct)) {
    parts.push(Math.round(discoveryPct) + '% descubrimiento');
  }
  return parts.join(' · ') || 'Mix personalizado con ML local';
}

function buildTrackSignature(artistName, trackTitle) {
  return deezer.normalizeArtist(artistName || '') + '::' + deezer.normalizeTitle(trackTitle || '');
}

function buildAlbumSignature(artistName, albumTitle) {
  return deezer.normalizeArtist(artistName || '') + '::' + deezer.normalizeTitle(albumTitle || '');
}

function enrichTrackListWithDeezer(ctx, tracks, budgetState, maxNewLookups) {
  const enriched = [];
  for (let i = 0; i < tracks.length; i += 1) {
    const trk = tracks[i];
    if (trk.deezer_id && trk.cover_url && trk.duration_ms > 0) {
      enriched.push(trk);
      continue;
    }
    if (budgetState.used >= maxNewLookups) {
      enriched.push(trk);
      continue;
    }
    budgetState.used += 1;
    const found = deezer.searchTrack(
      ctx,
      {
        title: trk.name,
        artist: trk.artists,
        album: trk.album_name || '',
      },
      { fetchIsrc: true }
    );
    if (found && found.deezerId) {
      enriched.push(
        toMornyeTrack(
          Object.assign({}, trk, {
            id: 'track:dz:' + found.deezerId,
            deezer_id: found.deezerId,
            name: found.title || trk.name,
            artists: found.artists || found.artistName || trk.artists,
            album_name: found.albumTitle || trk.album_name,
            album_id: found.albumId ? 'album:dz:' + found.albumId : trk.album_id,
            artist_id: found.artistId || trk.artist_id,
            duration_ms: found.durationMs || trk.duration_ms,
            cover_url: found.coverUrl || trk.cover_url,
            isrc: found.isrc || trk.isrc,
            release_date: found.releaseDate || trk.release_date,
            preview_url: found.previewUrl || trk.preview_url,
            explicit: found.explicit !== undefined ? found.explicit : trk.explicit,
            track_number: i + 1,
          }),
          i + 1
        )
      );
    } else {
      enriched.push(trk);
    }
  }
  return enriched;
}

function trainModel(ctx, settings, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const bypassCache = Boolean(opts.forceRefresh);
  const username = cleanString(settings.listenbrainz_username);

  if (!username) {
    return {
      ok: false,
      error: 'Configura tu nombre de usuario de ListenBrainz en los ajustes de la extensión.',
    };
  }

  const localTime = ctx.getLocalTime();
  const nowTs = localTime.timestamp;
  const tzOffsetMinutes = localTime.tzOffsetMinutes;
  const currentSlot = sessions.getTimeSlot(localTime.hour);

  ctx.log.info(
    '[ml] Starting training for user=' +
      username +
      ' limit=' +
      settings.history_limit +
      ' k=' +
      settings.num_clusters +
      ' exp=' +
      settings.exploration_weight
  );

  // 1. Fetch ListenBrainz history & stats
  const listens = listenbrainz.fetchListens(ctx, username, settings.history_limit, {
    bypassCache: bypassCache,
  });

  if (!Array.isArray(listens) || listens.length === 0) {
    const check = listenbrainz.validateUser(ctx, username);
    if (!check.exists) {
      return {
        ok: false,
        error: check.error || 'El usuario "' + username + '" no existe en ListenBrainz.',
      };
    }
    return {
      ok: false,
      error:
        'El usuario "' +
        username +
        '" no tiene escuchas públicas registradas en ListenBrainz todavía.',
    };
  }

  const topArtistsMonth = listenbrainz.fetchTopArtists(ctx, username, 'this_month', {
    bypassCache: bypassCache,
  });
  const topArtistsAll = listenbrainz.fetchTopArtists(ctx, username, 'all_time', {
    bypassCache: bypassCache,
  });
  const topAlbumsMonth = listenbrainz.fetchTopReleaseGroups(ctx, username, 'this_month', {
    bypassCache: bypassCache,
  });
  const topAlbumsAll = listenbrainz.fetchTopReleaseGroups(ctx, username, 'all_time', {
    bypassCache: bypassCache,
  });
  const cfRecs = listenbrainz.fetchCfRecommendations(ctx, username, 100, {
    bypassCache: bypassCache,
  });

  // 2. Canonical key registry (pass 1: register MBIDs from stats & listens so names resolve to MBIDs)
  const keys = createKeyRegistry();

  for (let i = 0; i < topArtistsAll.length; i += 1) {
    keys.registerArtist(topArtistsAll[i].artistName, topArtistsAll[i].artistMbid);
  }
  for (let i = 0; i < topArtistsMonth.length; i += 1) {
    keys.registerArtist(topArtistsMonth[i].artistName, topArtistsMonth[i].artistMbid);
  }
  for (let i = 0; i < listens.length; i += 1) {
    const l = listens[i];
    const mbid = Array.isArray(l.artistMbids) && l.artistMbids.length > 0 ? l.artistMbids[0] : null;
    keys.registerArtist(l.artistName, mbid);
  }

  // Register album MBIDs
  for (let i = 0; i < topAlbumsAll.length; i += 1) {
    const a = topAlbumsAll[i];
    const ak = keys.registerArtist(a.artistName, Array.isArray(a.artistMbids) ? a.artistMbids[0] : null);
    keys.registerAlbum(a.releaseGroupName, ak, a.releaseGroupMbid);
  }
  for (let i = 0; i < topAlbumsMonth.length; i += 1) {
    const a = topAlbumsMonth[i];
    const ak = keys.registerArtist(a.artistName, Array.isArray(a.artistMbids) ? a.artistMbids[0] : null);
    keys.registerAlbum(a.releaseGroupName, ak, a.releaseGroupMbid);
  }
  for (let i = 0; i < listens.length; i += 1) {
    const l = listens[i];
    const ak = keys.resolveArtistKey(l);
    if (l.releaseName) {
      keys.registerAlbum(l.releaseName, ak, l.releaseGroupMbid);
    }
  }

  // 3. Aggregate user history statistics with temporal decay
  const artistStats = Object.create(null); // artistKey -> { key, name, mbid, playCount, decayedWeight, recentWeight, albums: Set }
  const albumPlayStats = Object.create(null); // albumKey -> { key, title, artistKey, artistName, releaseGroupMbid, playCount, decayedWeight, recentWeight, caaCoverUrl }
  const trackPlayStats = Object.create(null); // trackKey -> { key, sig, trackName, artistName, artistKey, albumName, albumKey, recordingMbid, releaseGroupMbid, playCount, decayedWeight, lastPlayedAt }
  const knownTrackSigs = new Set();
  const knownArtistKeys = new Set();
  const recentArtistKeys = new Set();

  function ensureArtistStat(artistKey, name, mbid) {
    if (!artistKey) {
      return null;
    }
    if (!artistStats[artistKey]) {
      artistStats[artistKey] = {
        key: artistKey,
        name: cleanString(name || keys.artistKeyToName[artistKey] || 'Artista desconocido'),
        mbid: isUuid(mbid) ? mbid.toLowerCase() : (keys.artistKeyToMbid[artistKey] || null),
        playCount: 0,
        decayedWeight: 0,
        recentWeight: 0,
      };
    } else {
      if (!artistStats[artistKey].mbid && isUuid(mbid)) {
        artistStats[artistKey].mbid = mbid.toLowerCase();
      }
      if (artistStats[artistKey].name === 'Artista desconocido' && name) {
        artistStats[artistKey].name = cleanString(name);
      }
    }
    return artistStats[artistKey];
  }

  for (let i = 0; i < listens.length; i += 1) {
    const l = listens[i];
    const ts = sessions.extractTimestampSeconds(l);
    const ageDays = ts !== null ? Math.max(0, (nowTs - ts) / SECONDS_PER_DAY) : 30;
    const decay = sessions.temporalDecay(ageDays);

    const mbid = Array.isArray(l.artistMbids) && l.artistMbids.length > 0 ? l.artistMbids[0] : null;
    const artistKey = keys.resolveArtistKey(l);
    const albumKey = l.releaseName ? keys.resolveAlbumKey(l) : null;
    const trackKey = keys.resolveTrackKey(l);

    if (artistKey) {
      knownArtistKeys.add(artistKey);
      if (ageDays <= 14) {
        recentArtistKeys.add(artistKey);
      }
      const st = ensureArtistStat(artistKey, l.artistName, mbid);
      st.playCount += 1;
      st.decayedWeight += decay;
      if (ageDays <= 14) {
        st.recentWeight += decay;
      }
    }

    if (albumKey && l.releaseName) {
      if (!albumPlayStats[albumKey]) {
        albumPlayStats[albumKey] = {
          key: albumKey,
          title: l.releaseName,
          artistKey: artistKey,
          artistName: l.artistName,
          releaseGroupMbid: l.releaseGroupMbid || null,
          playCount: 0,
          decayedWeight: 0,
          recentWeight: 0,
          caaCoverUrl: l.releaseGroupMbid ? musicbrainz.getCoverArtUrl(l.releaseGroupMbid, 500) : null,
        };
      }
      albumPlayStats[albumKey].playCount += 1;
      albumPlayStats[albumKey].decayedWeight += decay;
      if (ageDays <= 14) {
        albumPlayStats[albumKey].recentWeight += decay;
      }
    }

    if (trackKey && l.trackName) {
      const sig = buildTrackSignature(l.artistName, l.trackName);
      knownTrackSigs.add(sig);
      if (!trackPlayStats[trackKey]) {
        trackPlayStats[trackKey] = {
          key: trackKey,
          sig: sig,
          trackName: l.trackName,
          artistName: l.artistName,
          artistKey: artistKey,
          albumName: l.releaseName || '',
          albumKey: albumKey,
          recordingMbid: l.recordingMbid || null,
          releaseGroupMbid: l.releaseGroupMbid || null,
          playCount: 0,
          decayedWeight: 0,
          lastPlayedAt: ts || 0,
        };
      }
      trackPlayStats[trackKey].playCount += 1;
      trackPlayStats[trackKey].decayedWeight += decay;
      if (ts && ts > trackPlayStats[trackKey].lastPlayedAt) {
        trackPlayStats[trackKey].lastPlayedAt = ts;
      }
    }
  }

  // Blend top artist stats (this_month & all_time) into artistStats
  for (let i = 0; i < topArtistsMonth.length; i += 1) {
    const a = topArtistsMonth[i];
    const ak = keys.registerArtist(a.artistName, a.artistMbid);
    if (ak) {
      knownArtistKeys.add(ak);
      const st = ensureArtistStat(ak, a.artistName, a.artistMbid);
      st.decayedWeight += Math.log1p(a.listenCount || 1) * 0.6;
      st.recentWeight += Math.log1p(a.listenCount || 1) * 0.5;
    }
  }
  for (let i = 0; i < topArtistsAll.length; i += 1) {
    const a = topArtistsAll[i];
    const ak = keys.registerArtist(a.artistName, a.artistMbid);
    if (ak) {
      knownArtistKeys.add(ak);
      const st = ensureArtistStat(ak, a.artistName, a.artistMbid);
      st.decayedWeight += Math.log1p(a.listenCount || 1) * 0.25;
    }
  }

  // Merge top release-groups into albumPlayStats
  function mergeTopReleaseGroups(rows, recentBoost) {
    for (let i = 0; i < rows.length; i += 1) {
      const rg = rows[i];
      const ak = keys.registerArtist(
        rg.artistName,
        Array.isArray(rg.artistMbids) && rg.artistMbids.length > 0 ? rg.artistMbids[0] : null
      );
      const albKey = keys.registerAlbum(rg.releaseGroupName, ak, rg.releaseGroupMbid);
      if (!albKey) {
        continue;
      }
      if (!albumPlayStats[albKey]) {
        albumPlayStats[albKey] = {
          key: albKey,
          title: rg.releaseGroupName,
          artistKey: ak,
          artistName: rg.artistName,
          releaseGroupMbid: rg.releaseGroupMbid || null,
          playCount: rg.listenCount || 1,
          decayedWeight: Math.log1p(rg.listenCount || 1) * (recentBoost ? 0.8 : 0.35),
          recentWeight: recentBoost ? Math.log1p(rg.listenCount || 1) * 0.8 : 0,
          caaCoverUrl: rg.releaseGroupMbid ? musicbrainz.getCoverArtUrl(rg.releaseGroupMbid, 500) : null,
        };
      } else {
        albumPlayStats[albKey].decayedWeight += Math.log1p(rg.listenCount || 1) * (recentBoost ? 0.5 : 0.2);
        if (recentBoost) {
          albumPlayStats[albKey].recentWeight += Math.log1p(rg.listenCount || 1) * 0.5;
        }
        if (!albumPlayStats[albKey].releaseGroupMbid && rg.releaseGroupMbid) {
          albumPlayStats[albKey].releaseGroupMbid = rg.releaseGroupMbid;
          albumPlayStats[albKey].caaCoverUrl = musicbrainz.getCoverArtUrl(rg.releaseGroupMbid, 500);
        }
      }
    }
  }
  mergeTopReleaseGroups(topAlbumsMonth, true);
  mergeTopReleaseGroups(topAlbumsAll, false);

  // 4. Session segmentation, PPMI co-occurrence, album affinity & fatigue
  const userSessions = sessions.segmentSessions(listens, sessions.DEFAULT_SESSION_GAP_SECONDS);
  const artistPpmi = sessions.buildPpmiMatrix(userSessions, keys.resolveArtistKey, {
    minCount: 2,
    maxNeighbors: 25,
  });
  const albumPpmi = sessions.buildPpmiMatrix(userSessions, keys.resolveAlbumKey, {
    minCount: 2,
    maxNeighbors: 20,
  });
  const albumAffinity = sessions.computeAlbumAffinity(userSessions, {
    albumKeyExtractor: keys.resolveAlbumKey,
    trackKeyExtractor: keys.resolveTrackKey,
  });
  const fatigueScores = sessions.computeFatigueScores(listens, nowTs, 7, {
    trackKeyExtractor: keys.resolveTrackKey,
    albumKeyExtractor: keys.resolveAlbumKey,
    artistKeyExtractor: keys.resolveArtistKey,
  });

  // Sort user artists by decayedWeight desc
  const rankedUserArtists = Object.keys(artistStats)
    .map(function (k) {
      return artistStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  // 5. Enrich top artists with MusicBrainz metadata first so no-MBID listens resolve MBIDs before Labs discovery
  const mbBudget = musicbrainz.createRequestBudget({
    maxRequests: 14,
    minIntervalMs: 1050,
    maxElapsedMs: 22000,
  });

  const artistMetaByKey = Object.create(null); // artistKey -> { tags, genres, year, mbid }
  const artistMbidToKey = Object.create(null); // lowercase artist MBID -> canonical artistKey
  const maxMbArtists = Math.min(rankedUserArtists.length, 14);
  for (let i = 0; i < maxMbArtists; i += 1) {
    const a = rankedUserArtists[i];
    if (a.mbid) {
      artistMbidToKey[a.mbid.toLowerCase()] = a.key;
    }
    const meta = musicbrainz.getArtistMetadata(
      ctx,
      { mbid: a.mbid, name: a.name },
      { budget: mbBudget }
    );
    if (meta) {
      const resolvedMbid = meta.mbid ? String(meta.mbid).toLowerCase() : (a.mbid ? a.mbid.toLowerCase() : null);
      artistMetaByKey[a.key] = {
        tags: Array.isArray(meta.tags) ? meta.tags : [],
        genres: [],
        year: meta.beginYear || null,
        mbid: resolvedMbid,
      };
      if (resolvedMbid) {
        artistMbidToKey[resolvedMbid] = a.key;
        if (!a.mbid) {
          a.mbid = resolvedMbid;
          keys.artistKeyToMbid[a.key] = resolvedMbid;
        }
      }
    }
  }

  // 6. Fetch ListenBrainz Labs similar artists for top artist MBIDs (including newly resolved MusicBrainz MBIDs)
  const seedArtistMbids = [];
  const seenSeedMbids = new Set();
  for (let i = 0; i < rankedUserArtists.length && seedArtistMbids.length < 12; i += 1) {
    const mbid = rankedUserArtists[i].mbid ? String(rankedUserArtists[i].mbid).toLowerCase() : '';
    if (mbid && !seenSeedMbids.has(mbid)) {
      seenSeedMbids.add(mbid);
      seedArtistMbids.push(mbid);
    }
  }
  const similarArtists =
    seedArtistMbids.length > 0
      ? listenbrainz.fetchSimilarArtists(ctx, seedArtistMbids, {
          maxSeedArtists: 12,
          limit: 30,
          bypassCache: bypassCache,
        })
      : [];

  for (let i = 0; i < similarArtists.length; i += 1) {
    keys.registerArtist(similarArtists[i].artistName, similarArtists[i].artistMbid);
  }

  // Enrich top release-groups with MusicBrainz tags/year (up to 4 if budget remains)
  const rankedUserAlbums = Object.keys(albumPlayStats)
    .map(function (k) {
      return albumPlayStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  const albumMetaByKey = Object.create(null);
  for (let i = 0; i < Math.min(rankedUserAlbums.length, 6); i += 1) {
    const alb = rankedUserAlbums[i];
    if (!alb.releaseGroupMbid && mbBudget.used >= mbBudget.maxRequests) {
      break;
    }
    const meta = musicbrainz.getReleaseGroupMetadata(
      ctx,
      { mbid: alb.releaseGroupMbid, artist: alb.artistName, title: alb.title },
      { budget: mbBudget }
    );
    if (meta) {
      albumMetaByKey[alb.key] = meta;
      if (meta.tags && meta.tags.length > 0 && alb.artistKey) {
        if (!artistMetaByKey[alb.artistKey]) {
          artistMetaByKey[alb.artistKey] = { tags: [], genres: [], year: meta.year || null, mbid: null };
        }
        if (artistMetaByKey[alb.artistKey].tags.length === 0) {
          artistMetaByKey[alb.artistKey].tags = meta.tags.slice(0, 8);
        }
        if (!artistMetaByKey[alb.artistKey].year && meta.year) {
          artistMetaByKey[alb.artistKey].year = meta.year;
        }
      }
    }
  }

  // Supplementary Deezer genre/year fallback for top artists lacking MB tags
  let dzFallbackCount = 0;
  for (let i = 0; i < Math.min(rankedUserArtists.length, 12) && dzFallbackCount < 6; i += 1) {
    const a = rankedUserArtists[i];
    const existing = artistMetaByKey[a.key];
    if (existing && existing.tags && existing.tags.length > 0) {
      continue;
    }
    dzFallbackCount += 1;
    const dzAlbs = deezer.getArtistAlbums(ctx, a.name, 2, { recordType: 'album' });
    if (dzAlbs.length > 0) {
      const dzDetail = deezer.searchAlbum(
        ctx,
        { title: dzAlbs[0].title, artist: a.name },
        { fetchDetails: true }
      );
      if (dzDetail) {
        if (!artistMetaByKey[a.key]) {
          artistMetaByKey[a.key] = { tags: [], genres: [], year: null, mbid: a.mbid };
        }
        if (Array.isArray(dzDetail.genres) && dzDetail.genres.length > 0) {
          artistMetaByKey[a.key].genres = dzDetail.genres;
        }
        if (!artistMetaByKey[a.key].year && dzDetail.year) {
          artistMetaByKey[a.key].year = dzDetail.year;
        }
      }
    }
  }

  // 7. Build artist feature documents & TF-IDF vectors
  const featureDocs = [];
  const entityTagsForNaming = Object.create(null);

  function addArtistFeatureDoc(artistKey, metaObj, coArtistMap, inheritedTagMap) {
    const tags = metaObj && Array.isArray(metaObj.tags) ? metaObj.tags : [];
    const genres = metaObj && Array.isArray(metaObj.genres) ? metaObj.genres : [];
    const year = metaObj && metaObj.year ? metaObj.year : null;

    const mergedTags = {};
    for (let i = 0; i < tags.length; i += 1) {
      const t = tags[i];
      if (typeof t === 'string') {
        const tok = vectors.normalizeToken(t);
        if (tok) {
          mergedTags[tok] = (mergedTags[tok] || 0) + 1;
        }
      } else if (t && typeof t === 'object' && t.name) {
        const tok = vectors.normalizeToken(t.name);
        const w = Number.isFinite(Number(t.count)) && Number(t.count) > 0 ? Math.log1p(Number(t.count)) : 1;
        if (tok) {
          mergedTags[tok] = (mergedTags[tok] || 0) + w;
        }
      }
    }
    for (let i = 0; i < genres.length; i += 1) {
      const tok = vectors.normalizeToken(genres[i]);
      if (tok) {
        mergedTags[tok] = (mergedTags[tok] || 0) + 1.2;
      }
    }
    if (inheritedTagMap && typeof inheritedTagMap === 'object') {
      const iKeys = Object.keys(inheritedTagMap);
      for (let i = 0; i < iKeys.length; i += 1) {
        const k = iKeys[i];
        mergedTags[k] = (mergedTags[k] || 0) + inheritedTagMap[k] * 0.65;
      }
    }

    const rawVec = vectors.buildEntityFeatures({
      tags: mergedTags,
      year: year,
      coArtists: coArtistMap || {},
    });

    // Guarantee non-empty vector for every artist (fallback to self-identity token)
    if (Object.keys(rawVec).length === 0) {
      rawVec['co:' + artistKey] = 1;
    }

    featureDocs.push({ id: artistKey, tokens: rawVec });

    // Record clean tags + decade for cluster naming
    const namingTags = {};
    const tKeys = Object.keys(mergedTags);
    for (let i = 0; i < tKeys.length; i += 1) {
      namingTags[tKeys[i]] = mergedTags[tKeys[i]];
    }
    const decadeTok = vectors.yearToDecade(year);
    if (decadeTok) {
      namingTags[decadeTok] = 1;
    }
    entityTagsForNaming[artistKey] = namingTags;
  }

  // User artists first
  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    const a = rankedUserArtists[i];
    const coMap = {};
    const ppmiRow = artistPpmi[a.key];
    if (ppmiRow) {
      const nKeys = Object.keys(ppmiRow);
      for (let j = 0; j < nKeys.length; j += 1) {
        coMap[nKeys[j]] = ppmiRow[nKeys[j]];
      }
    }
    // If an artist has no direct tags, inherit lightly from strongest PPMI neighbors that have tags
    let inherited = null;
    const directMeta = artistMetaByKey[a.key];
    if ((!directMeta || (directMeta.tags.length === 0 && directMeta.genres.length === 0)) && ppmiRow) {
      inherited = {};
      const nKeys = Object.keys(ppmiRow);
      for (let j = 0; j < nKeys.length; j += 1) {
        const nMeta = artistMetaByKey[nKeys[j]];
        if (nMeta && Array.isArray(nMeta.tags)) {
          for (let t = 0; t < Math.min(nMeta.tags.length, 5); t += 1) {
            const tagObj = nMeta.tags[t];
            const tok = vectors.normalizeToken(typeof tagObj === 'string' ? tagObj : tagObj.name);
            if (tok) {
              inherited[tok] = (inherited[tok] || 0) + Math.min(1, ppmiRow[nKeys[j]] / 3);
            }
          }
        }
      }
    }
    addArtistFeatureDoc(a.key, directMeta, coMap, inherited);
  }

  // Similar artists (inherit seed artist tags & co-artist links so they live in the exact same vector space)
  const seenFeatureIds = new Set(
    featureDocs.map(function (d) {
      return d.id;
    })
  );
  for (let i = 0; i < similarArtists.length; i += 1) {
    const sim = similarArtists[i];
    const simKey = keys.registerArtist(sim.artistName, sim.artistMbid);
    if (!simKey || seenFeatureIds.has(simKey)) {
      continue;
    }
    seenFeatureIds.add(simKey);
    const coMap = {};
    const inherited = {};
    const refs = Array.isArray(sim.referenceMbids) ? sim.referenceMbids : [];
    for (let r = 0; r < refs.length; r += 1) {
      const refMbid = String(refs[r]).toLowerCase();
      const refKey = artistMbidToKey[refMbid] || refMbid;
      coMap[refKey] = sim.score || 0.7;
      const refMeta = artistMetaByKey[refKey] || artistMetaByKey[refMbid];
      if (refMeta) {
        if (Array.isArray(refMeta.tags)) {
          for (let t = 0; t < Math.min(refMeta.tags.length, 6); t += 1) {
            const tagObj = refMeta.tags[t];
            const tok = vectors.normalizeToken(typeof tagObj === 'string' ? tagObj : tagObj.name);
            if (tok) {
              inherited[tok] = (inherited[tok] || 0) + (sim.score || 0.7);
            }
          }
        }
        if (Array.isArray(refMeta.genres)) {
          for (let g = 0; g < refMeta.genres.length; g += 1) {
            const tok = vectors.normalizeToken(refMeta.genres[g]);
            if (tok) {
              inherited[tok] = (inherited[tok] || 0) + (sim.score || 0.7);
            }
          }
        }
      }
    }
    addArtistFeatureDoc(simKey, artistMetaByKey[simKey] || null, coMap, inherited);
  }

  const tfidf = vectors.buildTfIdfVectors(featureDocs);
  const entityVectors = tfidf.vectors;
  const globalTagDf = tfidf.df;

  // Overall user taste centroid (for fallbacks when a circadian slot is empty)
  const allUserVecs = [];
  const allUserWeights = [];
  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    const v = entityVectors[rankedUserArtists[i].key];
    if (v && Object.keys(v).length > 0) {
      allUserVecs.push(v);
      allUserWeights.push(Math.max(0.1, rankedUserArtists[i].decayedWeight));
    }
  }
  const globalUserCentroid = vectors.centroid(allUserVecs, allUserWeights);

  // 8. Circadian Profile
  const circadianProfile = sessions.buildCircadianProfile(
    listens,
    entityVectors,
    tzOffsetMinutes,
    {
      keyExtractor: keys.resolveArtistKey,
      nowTs: nowTs,
    }
  );
  // Ensure empty circadian slots fall back cleanly to global user centroid
  for (let i = 0; i < sessions.TIME_SLOTS.length; i += 1) {
    const slot = sessions.TIME_SLOTS[i];
    if (!circadianProfile[slot] || Object.keys(circadianProfile[slot]).length === 0) {
      circadianProfile[slot] = globalUserCentroid;
    }
  }

  // 9. Spherical K-Means Clustering & Discriminative Cluster Naming
  const clusterItems = [];
  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    const a = rankedUserArtists[i];
    const vec = entityVectors[a.key];
    if (vec && Object.keys(vec).length > 0) {
      clusterItems.push({
        id: a.key,
        vector: vec,
        weight: Math.max(0.1, a.decayedWeight),
      });
    }
  }

  const effectiveK = Math.min(settings.num_clusters, Math.max(1, clusterItems.length));
  const kmResult = kmeans.sphericalKMeans(clusterItems, effectiveK, {
    maxIterations: 50,
    tolerance: 1e-4,
    seed: 42,
    restarts: 3,
  });
  const namedClusters = kmeans.nameClusters(kmResult.clusters, entityTagsForNaming, globalTagDf, {
    topTagCount: 4,
  });

  const clusters = kmResult.clusters.map(function (c, idx) {
    const named = namedClusters[idx] || {
      name: 'Taste Mix ' + (idx + 1),
      title: 'Taste Mix ' + (idx + 1),
      topTags: [],
      decade: null,
    };
    return {
      index: idx,
      name: named.name,
      title: named.title,
      topTags: named.topTags || [],
      decade: named.decade || null,
      centroid: c.centroid || globalUserCentroid,
      itemIds: c.itemIds || [],
      size: c.size || 0,
      totalWeight: c.totalWeight || 0,
    };
  });

  // 10. Build Candidate Pools (Tracks & Albums)
  const trackCandidateMap = Object.create(null); // sig -> candidate
  const albumCandidateMap = Object.create(null); // sig -> candidate

  function getArtistVectorOrFallback(artistKey, fallbackVec) {
    if (artistKey && entityVectors[artistKey] && Object.keys(entityVectors[artistKey]).length > 0) {
      return entityVectors[artistKey];
    }
    return fallbackVec || globalUserCentroid;
  }

  function addTrackCandidate(cand) {
    if (!cand || !cand.name || !cand.artists) {
      return;
    }
    const sig = buildTrackSignature(cand.artists, cand.name);
    if (!sig || sig === '::') {
      return;
    }
    const existing = trackCandidateMap[sig];
    if (!existing) {
      trackCandidateMap[sig] = cand;
      return;
    }
    // Merge stronger metadata & signals into existing candidate
    if (!existing.deezer_id && cand.deezer_id) {
      existing.id = cand.id;
      existing.deezer_id = cand.deezer_id;
      existing.cover_url = cand.cover_url || existing.cover_url;
      existing.duration_ms = cand.duration_ms || existing.duration_ms;
      existing.isrc = cand.isrc || existing.isrc;
      existing.album_name = cand.album_name || existing.album_name;
      existing.album_id = cand.album_id || existing.album_id;
      existing.artist_id = cand.artist_id || existing.artist_id;
      existing.release_date = cand.release_date || existing.release_date;
      existing.preview_url = cand.preview_url || existing.preview_url;
    }
    existing.cfScore = Math.max(existing.cfScore || 0, cand.cfScore || 0);
    if (cand.isDiscovery === false) {
      existing.isDiscovery = false;
    }
  }

  // 10a. User history tracks (familiar anchor tracks)
  const sortedHistoryTracks = Object.keys(trackPlayStats)
    .map(function (k) {
      return trackPlayStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  const maxHistoryTracks = Math.min(sortedHistoryTracks.length, 160);
  for (let i = 0; i < maxHistoryTracks; i += 1) {
    const t = sortedHistoryTracks[i];
    const caaCover = t.releaseGroupMbid ? musicbrainz.getCoverArtUrl(t.releaseGroupMbid, 500) : '';
    addTrackCandidate({
      id: makeTrackId({ recordingMbid: t.recordingMbid, artists: t.artistName, name: t.trackName }),
      trackKey: t.key,
      artistKey: t.artistKey,
      albumKey: t.albumKey,
      name: t.trackName,
      artists: t.artistName,
      album_name: t.albumName,
      cover_url: caaCover || '',
      duration_ms: 0,
      recordingMbid: t.recordingMbid,
      releaseGroupMbid: t.releaseGroupMbid,
      vector: getArtistVectorOrFallback(t.artistKey),
      cfScore: Math.min(0.35, 0.12 + 0.08 * Math.log1p(t.decayedWeight)),
      playCount: t.playCount,
      isDiscovery: false,
      isNovel: false,
    });
  }

  // 10b. ListenBrainz Collaborative Filtering recommendations
  let cfMbResolved = 0;
  for (let i = 0; i < cfRecs.length; i += 1) {
    const rec = cfRecs[i];
    let trackName = cleanString(rec.trackName || '');
    let artistName = cleanString(rec.artistName || '');
    let releaseName = cleanString(rec.releaseName || '');
    let releaseGroupMbid = rec.releaseGroupMbid || null;
    let isrc = '';
    let durationMs = 0;
    let coverUrl = releaseGroupMbid ? musicbrainz.getCoverArtUrl(releaseGroupMbid, 500) : '';
    let recArtistMbid = Array.isArray(rec.artistMbids) && rec.artistMbids.length > 0 ? rec.artistMbids[0] : null;

    if ((!trackName || !artistName) && rec.recordingMbid && cfMbResolved < 5 && mbBudget.used < mbBudget.maxRequests) {
      cfMbResolved += 1;
      const mbRec = musicbrainz.getRecordingMetadata(
        ctx,
        { mbid: rec.recordingMbid },
        { budget: mbBudget }
      );
      if (mbRec) {
        trackName = trackName || mbRec.title || '';
        artistName = artistName || mbRec.artistName || '';
        releaseName = releaseName || mbRec.releaseGroupTitle || mbRec.releaseTitle || '';
        releaseGroupMbid = releaseGroupMbid || mbRec.releaseGroupMbid || null;
        isrc = mbRec.isrc || '';
        durationMs = mbRec.lengthMs || 0;
        coverUrl = mbRec.coverArtUrl || coverUrl || '';
        if (!recArtistMbid && Array.isArray(mbRec.artistMbids) && mbRec.artistMbids.length > 0) {
          recArtistMbid = mbRec.artistMbids[0];
        }
      }
    }

    if (!trackName || !artistName) {
      continue;
    }

    const artistKey = keys.registerArtist(artistName, recArtistMbid);
    const albumKey = releaseName ? keys.registerAlbum(releaseName, artistKey, releaseGroupMbid) : null;
    const sig = buildTrackSignature(artistName, trackName);
    const isDisc = !knownTrackSigs.has(sig);

    addTrackCandidate({
      id: makeTrackId({ recordingMbid: rec.recordingMbid, artists: artistName, name: trackName }),
      trackKey: rec.recordingMbid ? rec.recordingMbid.toLowerCase() : ('trk:' + artistKey + '::' + deezer.normalizeTitle(trackName)),
      artistKey: artistKey,
      albumKey: albumKey,
      name: trackName,
      artists: artistName,
      album_name: releaseName,
      cover_url: coverUrl || '',
      duration_ms: durationMs,
      isrc: isrc,
      recordingMbid: rec.recordingMbid || null,
      releaseGroupMbid: releaseGroupMbid,
      vector: getArtistVectorOrFallback(artistKey),
      cfScore: clamp(Number(rec.score) || 0.6, 0.1, 1),
      playCount: isDisc ? 0 : 1,
      isDiscovery: isDisc,
      isNovel: isDisc,
    });
  }

  // 10c. Expand top similar artists via Deezer (tracks + albums for discovery)
  const maxSimArtistsExpand = Math.min(similarArtists.length, 10);
  for (let i = 0; i < maxSimArtistsExpand; i += 1) {
    const sim = similarArtists[i];
    const simKey = keys.registerArtist(sim.artistName, sim.artistMbid);
    const simVec = getArtistVectorOrFallback(simKey);
    const simScore = clamp(Number(sim.score) || 0.65, 0.25, 1);

    const topTracks = deezer.getArtistTopTracks(ctx, sim.artistName, 4, { resolveIsrcs: false });
    for (let t = 0; t < topTracks.length; t += 1) {
      const dzTrk = topTracks[t];
      const rankFactor = 1 - t * 0.08;
      const sig = buildTrackSignature(dzTrk.artistName || sim.artistName, dzTrk.title);
      const isDisc = !knownTrackSigs.has(sig);
      const albKey = dzTrk.albumTitle ? keys.registerAlbum(dzTrk.albumTitle, simKey, null) : null;

      addTrackCandidate({
        id: 'track:dz:' + dzTrk.deezerId,
        deezer_id: dzTrk.deezerId,
        trackKey: 'track:dz:' + dzTrk.deezerId,
        artistKey: simKey,
        albumKey: albKey,
        name: dzTrk.title,
        artists: dzTrk.artists || dzTrk.artistName || sim.artistName,
        album_name: dzTrk.albumTitle || '',
        album_id: dzTrk.albumId ? 'album:dz:' + dzTrk.albumId : '',
        artist_id: dzTrk.artistId || '',
        duration_ms: dzTrk.durationMs || 0,
        cover_url: dzTrk.coverUrl || '',
        isrc: dzTrk.isrc || '',
        release_date: dzTrk.releaseDate || '',
        preview_url: dzTrk.previewUrl || '',
        explicit: Boolean(dzTrk.explicit),
        vector: simVec,
        cfScore: clamp(simScore * rankFactor, 0.2, 1),
        playCount: isDisc ? 0 : 1,
        isDiscovery: isDisc,
        isNovel: isDisc,
      });
    }

    // Albums from similar artists for discovery & weekly shelves
    if (i < 8) {
      const dzAlbums = deezer.getArtistAlbums(ctx, sim.artistName, 3, { recordType: 'album' });
      for (let aIdx = 0; aIdx < dzAlbums.length; aIdx += 1) {
        const dzAlb = dzAlbums[aIdx];
        const albSig = buildAlbumSignature(dzAlb.artistName || sim.artistName, dzAlb.title);
        if (!albSig || albumCandidateMap[albSig]) {
          continue;
        }
        const albKey = keys.registerAlbum(dzAlb.title, simKey, null);
        const knownPlays = albumPlayStats[albKey] ? albumPlayStats[albKey].playCount : 0;
        const isNovelAlb = knownPlays === 0 && !knownArtistKeys.has(simKey);
        albumCandidateMap[albSig] = {
          id: 'album:dz:' + dzAlb.deezerId,
          deezer_id: dzAlb.deezerId,
          albumKey: albKey,
          artistKey: simKey,
          name: dzAlb.title,
          artists: dzAlb.artistName || sim.artistName,
          artist_id: dzAlb.artistId || '',
          cover_url: dzAlb.coverUrl || '',
          release_date: dzAlb.releaseDate || '',
          total_tracks: dzAlb.trackCount || 0,
          album_type: dzAlb.recordType || 'album',
          vector: simVec,
          cfScore: clamp(simScore * (1 - aIdx * 0.1), 0.3, 1),
          playCount: knownPlays,
          isNovel: isNovelAlb,
          novelty: knownPlays === 0 ? (knownArtistKeys.has(simKey) ? 0.78 : 1.0) : Math.exp(-0.35 * knownPlays),
        };
      }
    }
  }

  // 10d. Expand top 5 user artists via Deezer for crisp Deezer tracks & unplayed deep-cut albums
  for (let i = 0; i < Math.min(rankedUserArtists.length, 5); i += 1) {
    const a = rankedUserArtists[i];
    const aVec = getArtistVectorOrFallback(a.key);
    const dzTracks = deezer.getArtistTopTracks(ctx, a.name, 4, { resolveIsrcs: false });
    for (let t = 0; t < dzTracks.length; t += 1) {
      const dzTrk = dzTracks[t];
      const sig = buildTrackSignature(dzTrk.artistName || a.name, dzTrk.title);
      const isDisc = !knownTrackSigs.has(sig);
      const albKey = dzTrk.albumTitle ? keys.registerAlbum(dzTrk.albumTitle, a.key, null) : null;
      addTrackCandidate({
        id: 'track:dz:' + dzTrk.deezerId,
        deezer_id: dzTrk.deezerId,
        trackKey: 'track:dz:' + dzTrk.deezerId,
        artistKey: a.key,
        albumKey: albKey,
        name: dzTrk.title,
        artists: dzTrk.artists || dzTrk.artistName || a.name,
        album_name: dzTrk.albumTitle || '',
        album_id: dzTrk.albumId ? 'album:dz:' + dzTrk.albumId : '',
        artist_id: dzTrk.artistId || '',
        duration_ms: dzTrk.durationMs || 0,
        cover_url: dzTrk.coverUrl || '',
        isrc: dzTrk.isrc || '',
        release_date: dzTrk.releaseDate || '',
        preview_url: dzTrk.previewUrl || '',
        explicit: Boolean(dzTrk.explicit),
        vector: aVec,
        cfScore: isDisc ? 0.45 : 0.25,
        playCount: isDisc ? 0 : 2,
        isDiscovery: isDisc,
        isNovel: isDisc,
      });
    }

    const dzAlbums = deezer.getArtistAlbums(ctx, a.name, 3, { recordType: 'album' });
    for (let aIdx = 0; aIdx < dzAlbums.length; aIdx += 1) {
      const dzAlb = dzAlbums[aIdx];
      const albSig = buildAlbumSignature(dzAlb.artistName || a.name, dzAlb.title);
      if (!albSig || albumCandidateMap[albSig]) {
        continue;
      }
      const albKey = keys.registerAlbum(dzAlb.title, a.key, null);
      const knownPlays = albumPlayStats[albKey] ? albumPlayStats[albKey].playCount : 0;
      albumCandidateMap[albSig] = {
        id: 'album:dz:' + dzAlb.deezerId,
        deezer_id: dzAlb.deezerId,
        albumKey: albKey,
        artistKey: a.key,
        name: dzAlb.title,
        artists: dzAlb.artistName || a.name,
        artist_id: dzAlb.artistId || '',
        cover_url: dzAlb.coverUrl || '',
        release_date: dzAlb.releaseDate || '',
        total_tracks: dzAlb.trackCount || 0,
        album_type: dzAlb.recordType || 'album',
        vector: aVec,
        cfScore: knownPlays === 0 ? 0.55 : 0.3,
        playCount: knownPlays,
        isNovel: knownPlays === 0,
        novelty: knownPlays === 0 ? 0.72 : Math.exp(-0.35 * knownPlays),
      };
    }
  }

  // 10e. Add user albums (from listens & top release-groups) into albumCandidateMap
  for (let i = 0; i < Math.min(rankedUserAlbums.length, 40); i += 1) {
    const alb = rankedUserAlbums[i];
    const albSig = buildAlbumSignature(alb.artistName, alb.title);
    if (!albSig) {
      continue;
    }
    const aVec = getArtistVectorOrFallback(alb.artistKey);
    const existing = albumCandidateMap[albSig];
    const decayBoost = clamp(Math.log1p(alb.recentWeight || alb.decayedWeight) / 3, 0, 1);
    if (existing) {
      existing.albumKey = alb.key;
      existing.releaseGroupMbid = alb.releaseGroupMbid || existing.releaseGroupMbid;
      existing.playCount = Math.max(existing.playCount || 0, alb.playCount || 0);
      existing.cfScore = Math.max(existing.cfScore || 0, 0.25 + 0.35 * decayBoost);
      if (!existing.cover_url && alb.caaCoverUrl) {
        existing.cover_url = alb.caaCoverUrl;
      }
    } else {
      albumCandidateMap[albSig] = {
        id: makeAlbumId({ releaseGroupMbid: alb.releaseGroupMbid, artists: alb.artistName, name: alb.title }),
        albumKey: alb.key,
        artistKey: alb.artistKey,
        releaseGroupMbid: alb.releaseGroupMbid,
        name: alb.title,
        artists: alb.artistName,
        cover_url: alb.caaCoverUrl || '',
        release_date: albumMetaByKey[alb.key] && albumMetaByKey[alb.key].firstReleaseDate ? albumMetaByKey[alb.key].firstReleaseDate : '',
        total_tracks: 0,
        album_type: 'album',
        vector: aVec,
        cfScore: 0.25 + 0.4 * decayBoost,
        playCount: alb.playCount || 1,
        isNovel: false,
        novelty: Math.exp(-0.35 * (alb.playCount || 1)),
      };
    }
  }

  const allTrackCandidates = Object.keys(trackCandidateMap).map(function (sig) {
    return trackCandidateMap[sig];
  });
  const allAlbumCandidates = Object.keys(albumCandidateMap).map(function (sig) {
    return albumCandidateMap[sig];
  });

  // 11. Generate Cluster Mixes (Scoring -> MMR -> Sequencing -> Deezer enrichment)
  const dzTrackLookupBudget = { used: 0 };
  const MAX_TRAIN_TRACK_LOOKUPS = 18;
  const clusterMixes = [];

  for (let cIdx = 0; cIdx < clusters.length; cIdx += 1) {
    const cluster = clusters[cIdx];
    const seedKeys = cluster.itemIds.slice(0, 10);

    const scored = scorer.scoreCandidatesForCluster(allTrackCandidates, cluster.centroid, {
      explorationWeight: settings.exploration_weight,
      circadianProfile: circadianProfile,
      timeSlot: currentSlot,
      ppmiMatrix: artistPpmi,
      seedKeys: seedKeys,
      fatigueScores: fatigueScores,
    });

    const reranked = mmr.mmrRerank(scored, {
      explorationWeight: settings.exploration_weight,
      limit: TRACKS_PER_MIX,
      maxPerArtist: 2,
      dedupeId: true,
    });

    const sequenced = sequencer.sequenceTracks(reranked);
    let discoveryCount = 0;
    for (let i = 0; i < sequenced.length; i += 1) {
      if (sequenced[i].isDiscovery) {
        discoveryCount += 1;
      }
    }
    const discoveryPct =
      sequenced.length > 0 ? Math.round((discoveryCount / sequenced.length) * 100) : 0;

    const mornyeTracks = enrichTrackListWithDeezer(
      ctx,
      sequenced.map(function (t, i) {
        return toMornyeTrack(t, i + 1);
      }),
      dzTrackLookupBudget,
      MAX_TRAIN_TRACK_LOOKUPS
    );

    const mix = toMornyePlaylist(
      {
        id: 'mix:cluster:' + cIdx,
        name: cluster.title,
        description: formatTagsForDescription(cluster.topTags, discoveryPct),
      },
      mornyeTracks
    );
    mix.clusterIndex = cIdx;
    mix.discoveryPct = discoveryPct;
    mix.topTags = cluster.topTags;
    clusterMixes.push(mix);
  }

  // 12. Generate Circadian Mixes for all 4 slots (instant slot switching in getHomeFeed)
  const circadianMixes = Object.create(null);
  const topSeedKeys = rankedUserArtists.slice(0, 10).map(function (a) {
    return a.key;
  });

  for (let sIdx = 0; sIdx < sessions.TIME_SLOTS.length; sIdx += 1) {
    const slot = sessions.TIME_SLOTS[sIdx];
    const slotMeta = CIRCADIAN_SLOT_META[slot];
    const slotVec = circadianProfile[slot] || globalUserCentroid;

    const scored = scorer.scoreCandidatesForCluster(
      allTrackCandidates,
      slotVec,
      {
        explorationWeight: settings.exploration_weight,
        circadianVector: slotVec,
        ppmiMatrix: artistPpmi,
        seedKeys: topSeedKeys,
        fatigueScores: fatigueScores,
      },
      {
        alpha: 0.32,
        beta: 0.22,
        gamma: 0.28,
        delta: 0.18,
        eta: 0.35,
      }
    );

    const reranked = mmr.mmrRerank(scored, {
      explorationWeight: settings.exploration_weight,
      limit: TRACKS_PER_MIX,
      maxPerArtist: 2,
      dedupeId: true,
    });

    const sequenced = sequencer.sequenceTracks(reranked);
    let discCount = 0;
    for (let i = 0; i < sequenced.length; i += 1) {
      if (sequenced[i].isDiscovery) {
        discCount += 1;
      }
    }
    const discPct = sequenced.length > 0 ? Math.round((discCount / sequenced.length) * 100) : 0;

    // Enrich current slot aggressively; other slots reuse already-resolved Deezer candidates
    const baseTracks = sequenced.map(function (t, i) {
      return toMornyeTrack(t, i + 1);
    });
    const finalTracks =
      slot === currentSlot
        ? enrichTrackListWithDeezer(ctx, baseTracks, dzTrackLookupBudget, MAX_TRAIN_TRACK_LOOKUPS + 6)
        : baseTracks;

    const mix = toMornyePlaylist(
      {
        id: 'mix:now:' + slot,
        name: slotMeta.name,
        description: slotMeta.subtitle + ' · ' + discPct + '% descubrimiento',
      },
      finalTracks
    );
    mix.timeSlot = slot;
    mix.discoveryPct = discPct;
    circadianMixes[slot] = mix;
  }

  // 13. Score & Rerank Weekly Albums + Deep Discovery Albums
  const centroids = clusters.map(function (c) {
    return c.centroid;
  });
  const recentAlbumKeys = rankedUserAlbums.slice(0, 10).map(function (a) {
    return a.key;
  });

  const scoredWeekAlbums = scorer.scoreAlbumsForWeek(allAlbumCandidates, {
    centroids: centroids,
    circadianProfile: circadianProfile,
    timeSlot: currentSlot,
    ppmiMatrix: albumPpmi,
    seedKeys: recentAlbumKeys,
    fatigueScores: fatigueScores,
    albumAffinity: albumAffinity,
  });

  const rerankedWeek = mmr.mmrRerank(scoredWeekAlbums, {
    explorationWeight: Math.max(0.25, settings.exploration_weight * 0.8),
    limit: ALBUMS_PER_SHELF,
    maxPerArtist: 1,
    dedupeArtist: true,
    dedupeAlbum: true,
  });

  let scoredDiscoveryAlbums = scorer.scoreAlbumsDeepDiscovery(allAlbumCandidates, {
    centroids: centroids,
    circadianProfile: circadianProfile,
    timeSlot: currentSlot,
    ppmiMatrix: artistPpmi,
    seedKeys: topSeedKeys,
    fatigueScores: fatigueScores,
    albumAffinity: albumAffinity,
    maxFatigue: scorer.DEFAULT_DEEP_DISCOVERY_MAX_FATIGUE,
  });

  if (scoredDiscoveryAlbums.length === 0 && allAlbumCandidates.length > 0) {
    scoredDiscoveryAlbums = scorer.scoreAlbumsDeepDiscovery(allAlbumCandidates, {
      centroids: centroids,
      circadianProfile: circadianProfile,
      timeSlot: currentSlot,
      ppmiMatrix: artistPpmi,
      seedKeys: topSeedKeys,
      fatigueScores: fatigueScores,
      albumAffinity: albumAffinity,
      maxFatigue: 1.0,
    });
  }

  const weekAlbumIds = new Set(
    rerankedWeek.map(function (a) {
      return buildAlbumSignature(a.artists, a.name);
    })
  );
  const nonOverlappingDiscovery = scoredDiscoveryAlbums.filter(function (a) {
    return !weekAlbumIds.has(buildAlbumSignature(a.artists, a.name));
  });
  const discoveryPool =
    nonOverlappingDiscovery.length >= 3 ? nonOverlappingDiscovery : scoredDiscoveryAlbums;

  const rerankedDiscovery = mmr.mmrRerank(discoveryPool, {
    explorationWeight: Math.min(0.85, settings.exploration_weight + 0.2),
    limit: ALBUMS_PER_SHELF,
    maxPerArtist: 1,
    dedupeArtist: true,
    dedupeAlbum: true,
  });

  // Resolve Deezer album covers/IDs for shelf items (capped budget)
  const dzAlbumBudget = { used: 0 };
  const MAX_ALBUM_LOOKUPS = 14;

  function finalizeAlbumSummary(cand, shelfTag) {
    let dzId = cand.deezer_id || '';
    let coverUrl = cand.cover_url || '';
    let releaseDate = cand.release_date || '';
    let totalTracks = cand.total_tracks || 0;
    let albumType = cand.album_type || 'album';
    let artistId = cand.artist_id || '';

    if ((!dzId || !coverUrl) && dzAlbumBudget.used < MAX_ALBUM_LOOKUPS) {
      dzAlbumBudget.used += 1;
      const found = deezer.searchAlbum(
        ctx,
        { title: cand.name, artist: cand.artists },
        { fetchDetails: false }
      );
      if (found && found.deezerId) {
        dzId = found.deezerId;
        coverUrl = found.coverUrl || coverUrl;
        releaseDate = found.releaseDate || releaseDate;
        totalTracks = found.trackCount || totalTracks;
        albumType = found.recordType || albumType;
        artistId = found.artistId || artistId;
      }
    }

    if (!coverUrl && cand.releaseGroupMbid) {
      coverUrl = musicbrainz.getCoverArtUrl(cand.releaseGroupMbid, 500) || '';
    }

    const id = dzId ? 'album:dz:' + dzId : makeAlbumId(cand);
    const yearStr = releaseDate ? releaseDate.slice(0, 4) : '';
    const descParts = [];
    if (yearStr) {
      descParts.push(yearStr);
    }
    if (shelfTag === 'week') {
      if (cand.components && cand.components.albumAffinity >= 0.35) {
        descParts.push('Afinidad de álbum completo');
      } else {
        descParts.push('Alineado con tu semana');
      }
    } else {
      descParts.push('Descubrimiento ML');
    }

    return {
      id: id,
      deezer_id: dzId,
      releaseGroupMbid: cand.releaseGroupMbid || null,
      name: cand.name,
      artists: coerceArtistsString(cand.artists),
      artist_id: artistId,
      cover_url: coverUrl,
      release_date: releaseDate,
      total_tracks: totalTracks,
      album_type: albumType,
      description: descParts.join(' · '),
    };
  }

  const weekAlbums = rerankedWeek.map(function (a) {
    return finalizeAlbumSummary(a, 'week');
  });
  const discoveryAlbums = rerankedDiscovery.map(function (a) {
    return finalizeAlbumSummary(a, 'discovery');
  });

  // 14. Build compact, serializable model state for storage persistence
  const compactVectors = Object.create(null);
  const compactArtistNameToKey = Object.create(null);
  const compactArtistMbidByKey = Object.create(null);

  const vectorSaveList = rankedUserArtists
    .slice(0, 120)
    .map(function (a) {
      return a.key;
    })
    .concat(
      similarArtists.slice(0, 30).map(function (s) {
        return keys.registerArtist(s.artistName, s.artistMbid);
      })
    );

  const savedVecKeys = new Set();
  for (let i = 0; i < vectorSaveList.length; i += 1) {
    const k = vectorSaveList[i];
    if (!k || savedVecKeys.has(k) || !entityVectors[k]) {
      continue;
    }
    savedVecKeys.add(k);
    compactVectors[k] = pruneVector(entityVectors[k], 24);
    const name = keys.artistKeyToName[k];
    if (name) {
      const normName = deezer.normalizeArtist(name);
      if (normName) {
        compactArtistNameToKey[normName] = k;
      }
    }
    if (keys.artistKeyToMbid[k]) {
      compactArtistMbidByKey[k] = keys.artistKeyToMbid[k];
    }
  }

  const compactPpmi = Object.create(null);
  const ppmiKeys = Object.keys(artistPpmi);
  for (let i = 0; i < ppmiKeys.length && i < 100; i += 1) {
    const pk = ppmiKeys[i];
    const row = artistPpmi[pk];
    if (!row) {
      continue;
    }
    const nKeys = Object.keys(row).slice(0, 15);
    if (nKeys.length > 0) {
      const prunedRow = Object.create(null);
      for (let j = 0; j < nKeys.length; j += 1) {
        prunedRow[nKeys[j]] = Math.round(row[nKeys[j]] * 1000) / 1000;
      }
      compactPpmi[pk] = prunedRow;
    }
  }

  function pruneFatigueMap(mapObj) {
    const out = Object.create(null);
    if (!mapObj || typeof mapObj !== 'object') {
      return out;
    }
    const mKeys = Object.keys(mapObj);
    for (let i = 0; i < mKeys.length; i += 1) {
      const v = mapObj[mKeys[i]];
      if (Number.isFinite(v) && v >= 0.05) {
        out[mKeys[i]] = Math.round(v * 1000) / 1000;
      }
    }
    return out;
  }

  const model = {
    version: MODEL_SCHEMA_VERSION,
    username: username,
    settingsSignature: buildSettingsSignature(settings),
    trainedAt: Date.now(),
    stats: {
      listenCount: listens.length,
      sessionCount: userSessions.length,
      artistCount: rankedUserArtists.length,
      clusterCount: clusters.length,
      mixCount: clusterMixes.length + 1,
      weekAlbumCount: weekAlbums.length,
      discoveryAlbumCount: discoveryAlbums.length,
    },
    clusters: clusters.map(function (c) {
      return {
        index: c.index,
        name: c.name,
        title: c.title,
        topTags: c.topTags,
        decade: c.decade,
        centroid: pruneVector(c.centroid, 30),
        size: c.size,
        totalWeight: Math.round(c.totalWeight * 100) / 100,
      };
    }),
    circadianProfile: {
      morning: pruneVector(circadianProfile.morning, 30),
      afternoon: pruneVector(circadianProfile.afternoon, 30),
      evening: pruneVector(circadianProfile.evening, 30),
      late_night: pruneVector(circadianProfile.late_night, 30),
    },
    entityVectors: compactVectors,
    artistNameToKey: compactArtistNameToKey,
    artistKeyToName: keys.artistKeyToName,
    artistKeyToMbid: compactArtistMbidByKey,
    artistPpmi: compactPpmi,
    fatigueScores: {
      tracks: pruneFatigueMap(fatigueScores.tracks),
      albums: pruneFatigueMap(fatigueScores.albums),
      artists: pruneFatigueMap(fatigueScores.artists),
    },
    circadianMixes: circadianMixes,
    clusterMixes: clusterMixes,
    weekAlbums: weekAlbums,
    discoveryAlbums: discoveryAlbums,
  };

  ctx.log.info(
    '[ml] Training complete: listens=' +
      model.stats.listenCount +
      ' clusters=' +
      model.stats.clusterCount +
      ' weekAlbums=' +
      model.stats.weekAlbumCount +
      ' discoveryAlbums=' +
      model.stats.discoveryAlbumCount
  );

  return { ok: true, model: model };
}

// ---------------------------------------------------------------------------
// Extension Factory (Testable + Direct QuickJS Registration)
// ---------------------------------------------------------------------------

function createExtension(hostOverrides) {
  const ctx = createHostContext(hostOverrides);
  const state = {
    settings: parseSettings(DEFAULT_SETTINGS),
    model: null,
  };

  function isModelValid(model, settings) {
    if (!model || typeof model !== 'object') {
      return false;
    }
    if (model.version !== MODEL_SCHEMA_VERSION) {
      return false;
    }
    if (model.settingsSignature !== buildSettingsSignature(settings)) {
      return false;
    }
    const ttlMs = (settings.cache_ttl_hours || DEFAULT_SETTINGS.cache_ttl_hours) * 3600 * 1000;
    if (!Number.isFinite(model.trainedAt) || Date.now() - model.trainedAt > ttlMs) {
      return false;
    }
    if (!Array.isArray(model.clusterMixes) || !model.circadianMixes) {
      return false;
    }
    return true;
  }

  function loadCachedModel(allowExpired) {
    if (state.model) {
      if (allowExpired || isModelValid(state.model, state.settings)) {
        return state.model;
      }
    }
    const stored = ctx.storageGet(STORAGE_MODEL_KEY);
    if (stored && typeof stored === 'object' && stored.version === MODEL_SCHEMA_VERSION) {
      if (allowExpired || isModelValid(stored, state.settings)) {
        state.model = stored;
        return stored;
      }
    }
    return null;
  }

  function persistModel(model) {
    state.model = model;
    ctx.storageSet(STORAGE_MODEL_KEY, model);
  }

  function ensureModel(forceRefresh) {
    if (!forceRefresh) {
      const cached = loadCachedModel(false);
      if (cached) {
        return { ok: true, model: cached, fromCache: true };
      }
    }
    const result = trainModel(ctx, state.settings, { forceRefresh: Boolean(forceRefresh) });
    if (!result.ok) {
      return { ok: false, error: result.error };
    }
    persistModel(result.model);
    return { ok: true, model: result.model, fromCache: false };
  }

  function stripUriPrefix(rawId, expectedType) {
    const str = cleanString(String(rawId || ''));
    const fullPrefix = EXTENSION_ID + ':' + expectedType + ':';
    if (str.indexOf(fullPrefix) === 0) {
      return str.slice(fullPrefix.length);
    }
    return str;
  }

  function findPlaylistInModel(model, rawId) {
    if (!model) {
      return null;
    }
    const id = stripUriPrefix(rawId, 'playlist');
    if (model.circadianMixes) {
      const slots = Object.keys(model.circadianMixes);
      for (let i = 0; i < slots.length; i += 1) {
        const mix = model.circadianMixes[slots[i]];
        if (mix && mix.id === id) {
          return { mix: mix, kind: 'circadian', key: slots[i] };
        }
      }
    }
    if (Array.isArray(model.clusterMixes)) {
      for (let i = 0; i < model.clusterMixes.length; i += 1) {
        if (model.clusterMixes[i] && model.clusterMixes[i].id === id) {
          return { mix: model.clusterMixes[i], kind: 'cluster', key: i };
        }
      }
    }
    return null;
  }

  function findAlbumInModel(model, rawId) {
    if (!model) {
      return null;
    }
    const id = stripUriPrefix(rawId, 'album');
    const lists = [model.weekAlbums || [], model.discoveryAlbums || []];
    for (let l = 0; l < lists.length; l += 1) {
      for (let i = 0; i < lists[l].length; i += 1) {
        const alb = lists[l][i];
        if (!alb) {
          continue;
        }
        if (alb.id === id || (alb.deezer_id && (id === alb.deezer_id || id === 'album:dz:' + alb.deezer_id))) {
          return alb;
        }
      }
    }
    return null;
  }

  function findTrackInModel(model, rawId) {
    if (!model) {
      return null;
    }
    const id = stripUriPrefix(rawId, 'track');
    const mixes = [];
    if (model.circadianMixes) {
      const slots = Object.keys(model.circadianMixes);
      for (let i = 0; i < slots.length; i += 1) {
        if (model.circadianMixes[slots[i]]) {
          mixes.push(model.circadianMixes[slots[i]]);
        }
      }
    }
    if (Array.isArray(model.clusterMixes)) {
      for (let i = 0; i < model.clusterMixes.length; i += 1) {
        if (model.clusterMixes[i]) {
          mixes.push(model.clusterMixes[i]);
        }
      }
    }
    for (let m = 0; m < mixes.length; m += 1) {
      const tracks = mixes[m].tracks || [];
      for (let t = 0; t < tracks.length; t += 1) {
        const trk = tracks[t];
        if (
          trk &&
          (trk.id === id || (trk.deezer_id && (id === trk.deezer_id || id === 'track:dz:' + trk.deezer_id)))
        ) {
          return trk;
        }
      }
    }
    return null;
  }

  // -------------------------------------------------------------------------
  // Public Mornye Extension Object
  // -------------------------------------------------------------------------

  const extension = {
    initialize: function initialize(config) {
      const prevSig = buildSettingsSignature(state.settings);
      state.settings = parseSettings(config, DEFAULT_SETTINGS);
      if (buildSettingsSignature(state.settings) !== prevSig) {
        state.model = null;
      }
      ctx.log.info('[init] Configured Mornye ML Mixes for user=' + (state.settings.listenbrainz_username || '(unset)'));
    },

    cleanup: function cleanup() {
      state.model = null;
    },

    testConnection: function testConnection() {
      const username = cleanString(state.settings.listenbrainz_username);
      if (!username) {
        return {
          success: false,
          error: 'Introduce tu nombre de usuario de ListenBrainz antes de probar la conexión.',
        };
      }
      const res = listenbrainz.validateUser(ctx, username);
      if (!res.exists) {
        return {
          success: false,
          error: res.error || 'No se pudo validar el usuario "' + username + '" en ListenBrainz.',
        };
      }
      if (!res.hasListens) {
        return {
          success: false,
          error:
            'Conexión exitosa con ListenBrainz (@' +
            username +
            '), pero el perfil aún tiene 0 escuchas registradas.',
        };
      }
      if (!res.valid) {
        return {
          success: false,
          error: res.error || 'No se pudo validar el usuario "' + username + '" en ListenBrainz.',
        };
      }
      const countText =
        Number.isFinite(res.listenCount) && res.listenCount > 0
          ? res.listenCount + ' escuchas totales'
          : 'escuchas disponibles';
      return {
        success: true,
        message: 'Conexión exitosa con ListenBrainz para @' + username + ' (' + countText + ').',
      };
    },

    retrainModel: function retrainModel() {
      const username = cleanString(state.settings.listenbrainz_username);
      if (!username) {
        return {
          success: false,
          error: 'Configura tu nombre de usuario de ListenBrainz antes de reentrenar el modelo.',
        };
      }
      const res = ensureModel(true);
      if (!res.ok) {
        return {
          success: false,
          error: res.error || 'No se pudo reentrenar el modelo ML.',
        };
      }
      const s = res.model.stats;
      const totalAlbums = (s.weekAlbumCount || 0) + (s.discoveryAlbumCount || 0);
      return {
        success: true,
        message:
          'Modelo reentrenado para @' +
          res.model.username +
          ': ' +
          s.listenCount +
          ' escuchas, ' +
          s.clusterCount +
          ' clústeres, ' +
          s.mixCount +
          ' mixes y ' +
          totalAlbums +
          ' álbumes generados.',
      };
    },

    clearCache: function clearCache() {
      const removed = ctx.clearAllCache();
      state.model = null;
      return {
        success: true,
        message:
          'Caché limpiada correctamente (' +
          removed +
          ' entradas y modelo ML eliminados).',
      };
    },

    getHomeFeed: function getHomeFeed() {
      const username = cleanString(state.settings.listenbrainz_username);
      if (!username) {
        return {
          success: false,
          error:
            'Configura tu usuario de ListenBrainz en los ajustes de Mornye ML Mixes para generar tus mixes.',
        };
      }

      const ensured = ensureModel(false);
      if (!ensured.ok || !ensured.model) {
        return {
          success: false,
          error: ensured.error || 'No se pudo generar el feed ML desde ListenBrainz.',
        };
      }

      const model = ensured.model;
      const localTime = ctx.getLocalTime();
      const greeting = getSpanishGreeting(localTime.hour);
      const slot = sessions.getTimeSlot(localTime.hour);

      const nowMix =
        (model.circadianMixes && model.circadianMixes[slot]) ||
        (model.clusterMixes && model.clusterMixes[0]) ||
        null;

      const sections = [];

      // 1. Mix para este momento
      if (nowMix) {
        sections.push({
          uri: EXTENSION_ID + ':section:now',
          title: 'Mix para este momento',
          layout: 'featured',
          items: [
            toHomeFeedItem({
              id: nowMix.id,
              type: 'playlist',
              name: nowMix.name,
              artists: EXTENSION_DISPLAY_NAME,
              description: nowMix.description,
              cover_url: nowMix.cover_url,
              featured_cover_url: nowMix.cover_url,
              heading: greeting,
            }),
          ],
        });
      }

      // 2. Tus Mixes por Clúster
      if (Array.isArray(model.clusterMixes) && model.clusterMixes.length > 0) {
        sections.push({
          uri: EXTENSION_ID + ':section:clusters',
          title: 'Tus Mixes por Clúster',
          layout: 'shelf',
          items: model.clusterMixes.map(function (mix) {
            return toHomeFeedItem({
              id: mix.id,
              type: 'playlist',
              name: mix.name,
              artists: EXTENSION_DISPLAY_NAME,
              description: mix.description,
              cover_url: mix.cover_url,
            });
          }),
        });
      }

      // 3. Álbumes recomendados para tu semana
      if (Array.isArray(model.weekAlbums) && model.weekAlbums.length > 0) {
        sections.push({
          uri: EXTENSION_ID + ':section:week-albums',
          title: 'Álbumes recomendados para tu semana',
          layout: 'shelf',
          items: model.weekAlbums.map(function (alb) {
            return toHomeFeedItem({
              id: alb.id,
              type: 'album',
              name: alb.name,
              artists: alb.artists,
              description: alb.description,
              cover_url: alb.cover_url,
              release_date: alb.release_date,
            });
          }),
        });
      }

      // 4. Descubrimiento profundo de álbumes
      if (Array.isArray(model.discoveryAlbums) && model.discoveryAlbums.length > 0) {
        sections.push({
          uri: EXTENSION_ID + ':section:deep-discovery',
          title: 'Descubrimiento profundo de álbumes',
          layout: 'shelf',
          items: model.discoveryAlbums.map(function (alb) {
            return toHomeFeedItem({
              id: alb.id,
              type: 'album',
              name: alb.name,
              artists: alb.artists,
              description: alb.description,
              cover_url: alb.cover_url,
              release_date: alb.release_date,
            });
          }),
        });
      }

      return {
        success: true,
        greeting: greeting,
        sections: sections,
      };
    },

    getPlaylist: function getPlaylist(id) {
      if (!id) {
        return null;
      }
      let model = loadCachedModel(true);
      if (!model && cleanString(state.settings.listenbrainz_username)) {
        const ensured = ensureModel(false);
        if (ensured.ok) {
          model = ensured.model;
        }
      }
      const match = findPlaylistInModel(model, id);
      if (!match || !match.mix) {
        return null;
      }

      const mix = match.mix;
      const tracks = Array.isArray(mix.tracks) ? mix.tracks : [];

      // Lazily enrich any missing Deezer IDs / ISRCs (up to 12 per call)
      let needsEnrichment = false;
      for (let i = 0; i < tracks.length; i += 1) {
        if (!tracks[i].deezer_id || !tracks[i].isrc) {
          needsEnrichment = true;
          break;
        }
      }

      let finalTracks = tracks;
      if (needsEnrichment) {
        const lazyBudget = { used: 0 };
        const step1 = enrichTrackListWithDeezer(ctx, tracks, lazyBudget, 10);
        // Resolve ISRCs for tracks that have deezer_id but no isrc yet
        let isrcLookups = 0;
        finalTracks = step1.map(function (trk, idx) {
          if (trk.deezer_id && !trk.isrc && isrcLookups < 10) {
            isrcLookups += 1;
            const resolvedIsrc = deezer.resolveTrackIsrc(ctx, trk.deezer_id);
            if (resolvedIsrc) {
              return toMornyeTrack(Object.assign({}, trk, { isrc: resolvedIsrc }), idx + 1);
            }
          }
          return toMornyeTrack(trk, idx + 1);
        });
        mix.tracks = finalTracks;
        if (!mix.cover_url) {
          for (let i = 0; i < finalTracks.length; i += 1) {
            if (finalTracks[i].cover_url) {
              mix.cover_url = finalTracks[i].cover_url;
              break;
            }
          }
        }
        persistModel(model);
      }

      return toMornyePlaylist(
        {
          id: mix.id,
          name: mix.name,
          cover_url: mix.cover_url,
          description: mix.description,
        },
        finalTracks
      );
    },

    getAlbum: function getAlbum(id) {
      if (!id) {
        return null;
      }
      const cleanId = stripUriPrefix(id, 'album');
      const model = loadCachedModel(true);
      const cachedAlbum = findAlbumInModel(model, cleanId);

      let dzAlbumId = null;
      if (/^album:dz:(\d+)$/.test(cleanId)) {
        dzAlbumId = cleanId.replace(/^album:dz:/, '');
      } else if (/^\d+$/.test(cleanId)) {
        dzAlbumId = cleanId;
      } else if (cachedAlbum && cachedAlbum.deezer_id && /^\d+$/.test(String(cachedAlbum.deezer_id))) {
        dzAlbumId = String(cachedAlbum.deezer_id);
      }

      let dzAlbumMeta = null;
      if (!dzAlbumId && cachedAlbum) {
        const found = deezer.searchAlbum(
          ctx,
          { title: cachedAlbum.name, artist: cachedAlbum.artists },
          { fetchDetails: true }
        );
        if (found && found.deezerId) {
          dzAlbumId = found.deezerId;
          dzAlbumMeta = found;
        }
      }

      if (dzAlbumId) {
        const result = deezer.getAlbumTracks(ctx, dzAlbumId, { resolveIsrcs: false });
        if (result && Array.isArray(result.tracks) && result.tracks.length > 0) {
          const albInfo = result.album || dzAlbumMeta || cachedAlbum || {};
          return toMornyeAlbum(
            {
              id: cleanId.indexOf('album:') === 0 ? cleanId : 'album:dz:' + dzAlbumId,
              deezer_id: dzAlbumId,
              name: albInfo.title || albInfo.name || (cachedAlbum && cachedAlbum.name) || 'Álbum',
              artists:
                albInfo.artistName ||
                albInfo.artists ||
                (cachedAlbum && cachedAlbum.artists) ||
                'Artista desconocido',
              artist_id: albInfo.artistId || (cachedAlbum && cachedAlbum.artist_id) || '',
              cover_url: albInfo.coverUrl || (cachedAlbum && cachedAlbum.cover_url) || '',
              release_date: albInfo.releaseDate || (cachedAlbum && cachedAlbum.release_date) || '',
              album_type: albInfo.recordType || (cachedAlbum && cachedAlbum.album_type) || 'album',
              description: cachedAlbum ? cachedAlbum.description : '',
            },
            result.tracks
          );
        }
      }

      // Fallback: if Deezer album lookup returned empty tracks, try searching tracks by album + artist
      if (cachedAlbum && cachedAlbum.name && cachedAlbum.artists) {
        const fallbackTrack = deezer.searchTrack(
          ctx,
          { title: cachedAlbum.name, artist: cachedAlbum.artists, album: cachedAlbum.name },
          { fetchIsrc: true }
        );
        if (fallbackTrack && fallbackTrack.albumId) {
          const retry = deezer.getAlbumTracks(ctx, fallbackTrack.albumId, { resolveIsrcs: false });
          if (retry && Array.isArray(retry.tracks) && retry.tracks.length > 0) {
            return toMornyeAlbum(
              Object.assign({}, cachedAlbum, {
                id: cachedAlbum.id,
                deezer_id: fallbackTrack.albumId,
                cover_url: (retry.album && retry.album.coverUrl) || cachedAlbum.cover_url || fallbackTrack.coverUrl,
                release_date: (retry.album && retry.album.releaseDate) || cachedAlbum.release_date || '',
              }),
              retry.tracks
            );
          }
        }
        if (fallbackTrack) {
          return toMornyeAlbum(cachedAlbum, [fallbackTrack]);
        }
      }

      return null;
    },

    getTrack: function getTrack(id) {
      if (!id) {
        return null;
      }
      const cleanId = stripUriPrefix(id, 'track');

      // Direct Deezer ID lookup
      let dzId = null;
      if (/^track:dz:(\d+)$/.test(cleanId)) {
        dzId = cleanId.replace(/^track:dz:/, '');
      } else if (/^\d+$/.test(cleanId)) {
        dzId = cleanId;
      }

      if (dzId) {
        const found = deezer.getTrackById(ctx, dzId);
        if (found) {
          return toMornyeTrack(
            Object.assign({}, found, {
              id: cleanId.indexOf('track:') === 0 ? cleanId : 'track:dz:' + found.deezerId,
              deezer_id: found.deezerId,
            }),
            found.trackNumber || 1
          );
        }
      }

      // Lookup in cached model mixes
      const model = loadCachedModel(true);
      const cachedTrack = findTrackInModel(model, cleanId);
      if (cachedTrack) {
        if (!cachedTrack.deezer_id) {
          const resolved = deezer.searchTrack(
            ctx,
            {
              title: cachedTrack.name,
              artist: cachedTrack.artists,
              album: cachedTrack.album_name || '',
            },
            { fetchIsrc: true }
          );
          if (resolved && resolved.deezerId) {
            return toMornyeTrack(
              Object.assign({}, cachedTrack, resolved, {
                id: cachedTrack.id,
                deezer_id: resolved.deezerId,
              }),
              cachedTrack.track_number || 1
            );
          }
        }
        return toMornyeTrack(cachedTrack, cachedTrack.track_number || 1);
      }

      return null;
    },

    getRelatedTracks: function getRelatedTracks(seeds, options) {
      const opts = options && typeof options === 'object' ? options : {};
      const limit = clamp(
        Number.isFinite(Number(opts.limit)) ? Math.floor(Number(opts.limit)) : 25,
        1,
        50
      );

      // Defensively accept either Track[] (per Mornye contract) OR a single Track object
      const seedList = Array.isArray(seeds)
        ? seeds.filter(function (s) {
            return s && typeof s === 'object';
          })
        : seeds && typeof seeds === 'object'
        ? [seeds]
        : [];

      if (seedList.length === 0) {
        return [];
      }

      const model = loadCachedModel(true);
      const entityVectors = (model && model.entityVectors) || {};
      const artistNameToKey = (model && model.artistNameToKey) || {};
      const artistKeyToName = (model && model.artistKeyToName) || {};
      const artistKeyToMbid = (model && model.artistKeyToMbid) || {};
      const artistPpmi = (model && model.artistPpmi) || {};
      const fatigueScores = (model && model.fatigueScores) || null;
      const clusters = (model && Array.isArray(model.clusters) ? model.clusters : []);

      // Track seed exclusion sets so seed tracks are never duplicated in output
      const excludedIds = new Set();
      const excludedSigs = new Set();
      const excludedIsrcs = new Set();
      const seedArtistKeys = [];
      const seedArtistNames = [];
      const seedArtistMbids = [];
      const seedVecs = [];
      const seedWeights = [];

      for (let i = 0; i < seedList.length; i += 1) {
        const s = seedList[i];
        const weight = 1 / (i + 1);
        const sId = cleanString(String(s.id || ''));
        if (sId) {
          excludedIds.add(sId);
          excludedIds.add(stripUriPrefix(sId, 'track'));
        }
        if (s.deezer_id || s.deezerId) {
          const dz = String(s.deezer_id || s.deezerId);
          excludedIds.add(dz);
          excludedIds.add('track:dz:' + dz);
        }
        if (s.isrc) {
          excludedIsrcs.add(String(s.isrc).trim().toUpperCase());
        }
        const sName = cleanString(String(s.name || s.title || ''));
        const sArtistFull = coerceArtistsString(s.artists || s.artistName || s.artist);
        const primaryArtist = sArtistFull.split(',')[0].trim();
        if (sName && primaryArtist) {
          excludedSigs.add(buildTrackSignature(primaryArtist, sName));
        }
        if (primaryArtist && primaryArtist !== 'Artista desconocido') {
          if (seedArtistNames.indexOf(primaryArtist) === -1) {
            seedArtistNames.push(primaryArtist);
          }
          const normArt = deezer.normalizeArtist(primaryArtist);
          const aKey = artistNameToKey[normArt] || ('name:' + normArt);
          if (aKey && seedArtistKeys.indexOf(aKey) === -1) {
            seedArtistKeys.push(aKey);
          }
          const knownMbid = aKey && artistKeyToMbid[aKey] ? String(artistKeyToMbid[aKey]).toLowerCase() : '';
          if (knownMbid && seedArtistMbids.indexOf(knownMbid) === -1) {
            seedArtistMbids.push(knownMbid);
          }
          const knownVec = aKey && entityVectors[aKey] && Object.keys(entityVectors[aKey]).length > 0 ? entityVectors[aKey] : null;
          if (knownVec) {
            seedVecs.push(knownVec);
            seedWeights.push(weight);
          }
        }
      }

      // Resolve unseen seed artists (not in user's cached model) via budgeted MusicBrainz lookup
      const unseenSeedVectors = Object.create(null);
      const unseenToResolve = [];
      for (let i = 0; i < seedArtistNames.length && unseenToResolve.length < 2; i += 1) {
        const name = seedArtistNames[i];
        const normArt = deezer.normalizeArtist(name);
        const aKey = artistNameToKey[normArt] || ('name:' + normArt);
        const hasMbid = Boolean(aKey && artistKeyToMbid[aKey]);
        const hasVec = Boolean(aKey && entityVectors[aKey] && Object.keys(entityVectors[aKey]).length > 0);
        if (!hasMbid || !hasVec) {
          unseenToResolve.push({ name: name, normArt: normArt, aKey: aKey, weight: 1 / (i + 1) });
        }
      }
      if (unseenToResolve.length > 0) {
        const relMbBudget = musicbrainz.createRequestBudget({
          maxRequests: 2,
          minIntervalMs: 1050,
          maxElapsedMs: 5000,
        });
        for (let i = 0; i < unseenToResolve.length; i += 1) {
          const item = unseenToResolve[i];
          const meta = musicbrainz.getArtistMetadata(
            ctx,
            { name: item.name },
            { budget: relMbBudget }
          );
          if (meta) {
            if (meta.mbid) {
              const resolvedMbid = String(meta.mbid).toLowerCase();
              if (seedArtistMbids.indexOf(resolvedMbid) === -1) {
                seedArtistMbids.push(resolvedMbid);
              }
            }
            const rawFeat = vectors.buildEntityFeatures({
              tags: Array.isArray(meta.tags) ? meta.tags : [],
              year: meta.beginYear || null,
            });
            const normVec = vectors.l2Normalize(rawFeat);
            if (Object.keys(normVec).length > 0) {
              unseenSeedVectors[item.normArt] = normVec;
              seedVecs.push(normVec);
              seedWeights.push(item.weight);
            }
          }
        }
      }

      // Build combined query vector (seed artists + nearest cluster centroid if available)
      const hasSeedVector = seedVecs.length > 0;
      let queryVector = hasSeedVector ? vectors.centroid(seedVecs, seedWeights) : {};
      if (Object.keys(queryVector).length > 0 && clusters.length > 0) {
        let bestCluster = null;
        let bestSim = 0;
        for (let i = 0; i < clusters.length; i += 1) {
          const sim = vectors.cosineSimilarity(queryVector, clusters[i].centroid || {});
          if (sim > bestSim) {
            bestSim = sim;
            bestCluster = clusters[i];
          }
        }
        if (bestCluster && bestSim >= 0.25) {
          queryVector = vectors.centroid([queryVector, bestCluster.centroid], [0.75, 0.25]);
        }
      }

      function isSeedTrack(trk) {
        const id = cleanString(String(trk.id || ''));
        if (id && (excludedIds.has(id) || excludedIds.has(stripUriPrefix(id, 'track')))) {
          return true;
        }
        if (trk.deezer_id && (excludedIds.has(String(trk.deezer_id)) || excludedIds.has('track:dz:' + trk.deezer_id))) {
          return true;
        }
        if (trk.isrc && excludedIsrcs.has(String(trk.isrc).trim().toUpperCase())) {
          return true;
        }
        const sig = buildTrackSignature(trk.artists || trk.artistName || '', trk.name || trk.title || '');
        if (sig && excludedSigs.has(sig)) {
          return true;
        }
        return false;
      }

      // Collect candidate pool
      const candidateBySig = Object.create(null);

      function addRelatedCandidate(cand) {
        if (!cand || !cand.name || !cand.artists || isSeedTrack(cand)) {
          return;
        }
        const sig = buildTrackSignature(cand.artists, cand.name);
        if (!sig || sig === '::') {
          return;
        }
        if (!candidateBySig[sig]) {
          candidateBySig[sig] = cand;
        } else {
          candidateBySig[sig].cfScore = Math.max(candidateBySig[sig].cfScore || 0, cand.cfScore || 0);
          if (!candidateBySig[sig].deezer_id && cand.deezer_id) {
            candidateBySig[sig] = Object.assign({}, candidateBySig[sig], cand);
          }
        }
      }

      function resolveCandidateVector(artistName, fallbackVec) {
        const normArt = deezer.normalizeArtist(artistName || '');
        const aKey = artistNameToKey[normArt] || ('name:' + normArt);
        if (aKey && entityVectors[aKey] && Object.keys(entityVectors[aKey]).length > 0) {
          return { artistKey: aKey, vector: entityVectors[aKey] };
        }
        if (normArt && unseenSeedVectors[normArt]) {
          return { artistKey: aKey, vector: unseenSeedVectors[normArt] };
        }
        return { artistKey: aKey, vector: fallbackVec || queryVector };
      }

      // Source 2: PPMI session-neighbor artists via Deezer
      const neighborScores = Object.create(null);
      for (let i = 0; i < seedArtistKeys.length; i += 1) {
        const row = artistPpmi[seedArtistKeys[i]];
        if (!row) {
          continue;
        }
        const nKeys = Object.keys(row);
        for (let j = 0; j < nKeys.length; j += 1) {
          const nk = nKeys[j];
          neighborScores[nk] = (neighborScores[nk] || 0) + row[nk];
        }
      }
      const topPpmiNeighbors = Object.keys(neighborScores)
        .sort(function (a, b) {
          return neighborScores[b] - neighborScores[a];
        })
        .slice(0, 4);

      for (let i = 0; i < topPpmiNeighbors.length; i += 1) {
        const nk = topPpmiNeighbors[i];
        const nName = artistKeyToName[nk];
        if (!nName) {
          continue;
        }
        const dzTracks = deezer.getArtistTopTracks(ctx, nName, 5, { resolveIsrcs: false });
        for (let t = 0; t < dzTracks.length; t += 1) {
          const dt = dzTracks[t];
          addRelatedCandidate(
            Object.assign(toMornyeTrack(dt, t + 1), {
              artistKey: nk,
              vector: entityVectors[nk] || queryVector,
              cfScore: clamp(0.55 + Math.min(0.4, neighborScores[nk] / 6), 0.3, 0.95),
            })
          );
        }
      }

      // Source 3: ListenBrainz Labs similar artists (works for both seen & unseen MB-resolved seeds)
      if (seedArtistMbids.length > 0) {
        const sims = listenbrainz.fetchSimilarArtists(ctx, seedArtistMbids, {
          maxSeedArtists: 3,
          limit: 8,
        });
        for (let i = 0; i < Math.min(sims.length, 6); i += 1) {
          const sim = sims[i];
          const dzTracks = deezer.getArtistTopTracks(ctx, sim.artistName, 4, { resolveIsrcs: false });
          const resolved = resolveCandidateVector(sim.artistName, queryVector);
          for (let t = 0; t < dzTracks.length; t += 1) {
            addRelatedCandidate(
              Object.assign(toMornyeTrack(dzTracks[t], t + 1), {
                artistKey: resolved.artistKey,
                vector: resolved.vector,
                cfScore: clamp(sim.score || 0.7, 0.3, 1),
              })
            );
          }
        }
      }

      // Source 4: Seed artists' own Deezer top tracks (excluding the seed tracks themselves)
      for (let i = 0; i < Math.min(seedArtistNames.length, 2); i += 1) {
        const sArtist = seedArtistNames[i];
        const dzTracks = deezer.getArtistTopTracks(ctx, sArtist, 6, { resolveIsrcs: false });
        const resolved = resolveCandidateVector(sArtist, queryVector);
        for (let t = 0; t < dzTracks.length; t += 1) {
          addRelatedCandidate(
            Object.assign(toMornyeTrack(dzTracks[t], t + 1), {
              artistKey: resolved.artistKey,
              vector: resolved.vector,
              cfScore: 0.5,
            })
          );
        }
      }

      // Source 1: Cached model mixes — blend into main pool only when queryVector has real features;
      // otherwise reserve strictly as lower-priority backfill when external sources yield < limit tracks.
      const cachedMixBackfill = [];
      if (model) {
        const allMixes = (model.clusterMixes || []).slice();
        if (model.circadianMixes) {
          const slots = Object.keys(model.circadianMixes);
          for (let i = 0; i < slots.length; i += 1) {
            if (model.circadianMixes[slots[i]]) {
              allMixes.push(model.circadianMixes[slots[i]]);
            }
          }
        }
        for (let m = 0; m < allMixes.length; m += 1) {
          const tracks = allMixes[m].tracks || [];
          for (let t = 0; t < tracks.length; t += 1) {
            const trk = tracks[t];
            if (isSeedTrack(trk)) {
              continue;
            }
            const primaryArt = coerceArtistsString(trk.artists).split(',')[0].trim();
            const resolved = resolveCandidateVector(primaryArt, {});
            const cand = Object.assign({}, trk, {
              artistKey: resolved.artistKey,
              vector: resolved.vector,
              cfScore: 0.35,
            });
            if (hasSeedVector) {
              addRelatedCandidate(cand);
            } else {
              cachedMixBackfill.push(cand);
            }
          }
        }
      }

      const candidates = Object.keys(candidateBySig).map(function (sig) {
        return candidateBySig[sig];
      });
      if (candidates.length === 0 && cachedMixBackfill.length === 0) {
        return [];
      }

      const localTime = ctx.getLocalTime();
      const useCircadian = hasSeedVector && model ? model.circadianProfile : null;
      const scored = scorer.scoreCandidatesForCluster(candidates, queryVector, {
        explorationWeight: state.settings.exploration_weight,
        circadianProfile: useCircadian,
        timeSlot: sessions.getTimeSlot(localTime.hour),
        ppmiMatrix: artistPpmi,
        seedKeys: seedArtistKeys,
        fatigueScores: fatigueScores,
      });

      const reranked = mmr.mmrRerank(scored, {
        explorationWeight: state.settings.exploration_weight,
        limit: limit,
        maxPerArtist: 2,
        dedupeId: true,
      });

      let finalSelection = sequencer.sequenceTracks(reranked);

      // Lower-priority backfill from cached mixes only if unseen seed had no vector and external sources < limit
      if (!hasSeedVector && finalSelection.length < limit && cachedMixBackfill.length > 0) {
        const seenSigs = new Set(
          finalSelection.map(function (t) {
            return buildTrackSignature(t.artists, t.name);
          })
        );
        const backfillCandidates = [];
        for (let i = 0; i < cachedMixBackfill.length; i += 1) {
          const b = cachedMixBackfill[i];
          const sig = buildTrackSignature(b.artists, b.name);
          if (!seenSigs.has(sig)) {
            seenSigs.add(sig);
            backfillCandidates.push(b);
          }
        }
        const scoredBackfill = scorer.scoreCandidatesForCluster(backfillCandidates, {}, {
          explorationWeight: state.settings.exploration_weight,
          circadianProfile: model ? model.circadianProfile : null,
          timeSlot: sessions.getTimeSlot(localTime.hour),
          fatigueScores: fatigueScores,
        });
        const extra = mmr.mmrRerank(scoredBackfill, {
          explorationWeight: state.settings.exploration_weight,
          limit: limit - finalSelection.length,
          maxPerArtist: 2,
          dedupeId: true,
        });
        finalSelection = finalSelection.concat(extra);
      }

      return finalSelection.slice(0, limit).map(function (trk, idx) {
        return toMornyeTrack(trk, idx + 1);
      });
    },

    searchTracks: function searchTracks(query, limit) {
      const cleanQuery = cleanString(String(query || ''));
      if (!cleanQuery) {
        return { tracks: [], total: 0 };
      }
      const safeLimit = clamp(
        Number.isFinite(Number(limit)) ? Math.floor(Number(limit)) : 15,
        1,
        50
      );

      const cacheKey = 'dz:search_tracks:' + deezer.normalizeText(cleanQuery) + ':' + safeLimit;
      const cached = ctx.cacheGet(cacheKey);
      if (cached && Array.isArray(cached.tracks)) {
        return cached;
      }

      const url =
        deezer.DEEZER_BASE +
        '/search/track?q=' +
        encodeURIComponent(cleanQuery) +
        '&limit=' +
        safeLimit;
      const res = ctx.httpGet(url, { Accept: 'application/json' });
      if (!res || !res.ok || !res.body) {
        return { tracks: [], total: 0 };
      }

      let data = null;
      try {
        data = typeof res.body === 'string' ? JSON.parse(res.body) : res.body;
      } catch (_) {
        return { tracks: [], total: 0 };
      }

      const rows = data && Array.isArray(data.data) ? data.data : [];
      const tracks = [];
      for (let i = 0; i < rows.length; i += 1) {
        const row = rows[i];
        if (!row || !row.id || !row.title) {
          continue;
        }
        const cover =
          (row.album && (row.album.cover_xl || row.album.cover_big || row.album.cover_medium || row.album.cover)) ||
          '';
        tracks.push(
          toMornyeTrack(
            {
              id: 'track:dz:' + row.id,
              deezer_id: String(row.id),
              name: row.title,
              artists: (row.artist && row.artist.name) || 'Artista desconocido',
              artist_id: row.artist && row.artist.id ? String(row.artist.id) : '',
              album_name: (row.album && row.album.title) || '',
              album_id: row.album && row.album.id ? 'album:dz:' + row.album.id : '',
              duration_ms: Number(row.duration) > 0 ? Math.round(Number(row.duration) * 1000) : 0,
              cover_url: cover,
              preview_url: row.preview || '',
              explicit: Boolean(row.explicit_lyrics),
              isrc: row.isrc || '',
            },
            i + 1
          )
        );
      }

      const output = {
        tracks: tracks,
        total: Number.isFinite(Number(data && data.total)) ? Number(data.total) : tracks.length,
      };
      ctx.cacheSet(cacheKey, output, 3600);
      return output;
    },
  };

  return extension;
}

const extension = createExtension();

if (typeof registerExtension === 'function') {
  registerExtension(extension);
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    extension: extension,
    createExtension: createExtension,
    DEFAULT_SETTINGS: DEFAULT_SETTINGS,
    parseSettings: parseSettings,
    getSpanishGreeting: getSpanishGreeting,
    toMornyeTrack: toMornyeTrack,
    toMornyeAlbum: toMornyeAlbum,
    toMornyePlaylist: toMornyePlaylist,
  };
}
