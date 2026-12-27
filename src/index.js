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

const taxonomy = require('./ml/taxonomy');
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
const MODEL_SCHEMA_VERSION = 2;

const STORAGE_MODEL_KEY = 'mml:model:v2';
const LEGACY_STORAGE_MODEL_KEY = 'mml:model:v1';
const STORAGE_CACHE_INDEX_KEY = 'mml:cache_index:v1';
const STORAGE_CACHE_PREFIX = 'mml:c:';

const MAX_TRACKED_CACHE_KEYS = 800;
const TRACKS_PER_MIX = 22;
const MIN_COHERENT_TRACKS_PER_MIX = 4;
const MIN_CLUSTER_GENRE_SIMILARITY = 0.3;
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

/**
 * Unicode-safe text normalizer: strips Latin diacritics (NFC-preserving) while
 * keeping Japanese (Kanji/Kana), Korean (Hangul), Cyrillic, and Latin letters/digits.
 */
function normalizeUnicodeText(str) {
  return taxonomy
    .stripLatinDiacritics(String(str || ''))
    .toLowerCase()
    .replace(/[\u2018\u2019'`]/g, '')
    .replace(/&/g, ' and ')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function slugify(str) {
  const norm = normalizeUnicodeText(str || '');
  if (!norm) {
    return 'item';
  }
  return norm.replace(/\s+/g, '-').slice(0, 64);
}

function extractValidReleaseYear(raw) {
  return vectors.parseYear(raw, 1920, 2030);
}

function computeMedianYear(years) {
  if (!Array.isArray(years) || years.length === 0) {
    return null;
  }
  const valid = [];
  for (let i = 0; i < years.length; i += 1) {
    const y = extractValidReleaseYear(years[i]);
    if (y !== null) {
      valid.push(y);
    }
  }
  if (valid.length === 0) {
    return null;
  }
  valid.sort(function (a, b) {
    return a - b;
  });
  return valid[Math.floor(valid.length / 2)];
}

/**
 * Project a single raw feature document (`buildEntityFeatureDoc` output) into
 * the exact same block-normalized TF-IDF vector space produced by
 * `vectors.buildBlockNormalizedVectors`.
 */
function vectorizeDocWithIdf(rawDoc, idfMap, docCount) {
  if (!rawDoc || typeof rawDoc !== 'object' || !vectors.hasGenreFeatures(rawDoc)) {
    return {};
  }
  const bw = vectors.DEFAULT_BLOCK_WEIGHTS;
  const effDocs = Number.isFinite(docCount) && docCount > 0 ? docCount : 1;
  const unseenIdf = idfMap ? Math.log((effDocs + 1) / 2) + 1 : 1;

  const blocks = {
    genre: {},
    macro: {},
    era: {},
    secondary: {},
    other: {},
  };

  const terms = Object.keys(rawDoc);
  for (let i = 0; i < terms.length; i += 1) {
    const term = terms[i];
    const rawTf = rawDoc[term];
    if (!Number.isFinite(rawTf) || rawTf <= 0) {
      continue;
    }
    if (term.indexOf('genre:') === 0) {
      const idfVal =
        idfMap && Object.prototype.hasOwnProperty.call(idfMap, term)
          ? idfMap[term]
          : unseenIdf;
      if (Number.isFinite(idfVal) && idfVal > 0) {
        blocks.genre[term] = Math.log1p(rawTf) * idfVal;
      }
    } else if (term.indexOf('macro:') === 0) {
      const idfVal =
        idfMap && Object.prototype.hasOwnProperty.call(idfMap, term)
          ? idfMap[term]
          : 1;
      blocks.macro[term] = Math.log1p(rawTf) * (Number.isFinite(idfVal) && idfVal > 0 ? idfVal : 1);
    } else if (term.indexOf('era:') === 0 || term.indexOf('decade:') === 0) {
      blocks.era[term] = rawTf;
    } else if (
      term.indexOf('area:') === 0 ||
      term.indexOf('script:') === 0 ||
      term.indexOf('audio:') === 0 ||
      term.indexOf('co:') === 0
    ) {
      blocks.secondary[term] = rawTf;
    } else {
      const idfVal =
        idfMap && Object.prototype.hasOwnProperty.call(idfMap, term)
          ? idfMap[term]
          : unseenIdf;
      if (Number.isFinite(idfVal) && idfVal > 0) {
        blocks.other[term] = Math.log1p(rawTf) * idfVal;
      }
    }
  }

  if (
    vectors.norm(blocks.genre) <= 0 &&
    vectors.norm(blocks.macro) <= 0 &&
    vectors.norm(blocks.other) <= 0
  ) {
    return {};
  }

  const combined = {};
  const blockNames = ['genre', 'macro', 'era', 'secondary', 'other'];
  for (let b = 0; b < blockNames.length; b += 1) {
    const bName = blockNames[b];
    const weight = bw[bName];
    if (!Number.isFinite(weight) || weight <= 0) {
      continue;
    }
    const unitBlock = vectors.l2Normalize(blocks[bName]);
    if (vectors.norm(unitBlock) > 0) {
      vectors.addScaled(combined, unitBlock, Math.sqrt(weight));
    }
  }

  return vectors.l2Normalize(combined);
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

  // Tracked TTL cache layered over Mornye storage (batched index flush)
  let cacheIndex = null;
  let cacheIndexDirty = false;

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
    cacheIndexDirty = false;
    storageSet(STORAGE_CACHE_INDEX_KEY, list);
  }

  function flushCacheIndex() {
    if (cacheIndexDirty && Array.isArray(cacheIndex)) {
      saveCacheIndex(cacheIndex);
    }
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
    cacheIndexDirty = true;
  }

  function untrackCacheKey(key) {
    const idx = loadCacheIndex();
    const pos = idx.indexOf(key);
    if (pos !== -1) {
      idx.splice(pos, 1);
      cacheIndexDirty = true;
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
    cacheIndexDirty = false;
    storageRemove(STORAGE_CACHE_INDEX_KEY);
    storageRemove(STORAGE_MODEL_KEY);
    storageRemove(LEGACY_STORAGE_MODEL_KEY);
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
    flushCacheIndex: flushCacheIndex,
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
    const primaryName = deezer.extractPrimaryArtist(cleanName) || cleanName;
    const normName = deezer.normalizeArtist(primaryName);
    const fullNormName = deezer.normalizeArtist(cleanName);
    const cleanMbid = isUuid(mbid) ? mbid.trim().toLowerCase() : '';

    let key = null;
    if (cleanMbid) {
      key = cleanMbid;
      if (normName && !artistNameToKey[normName]) {
        artistNameToKey[normName] = key;
      }
      if (fullNormName && fullNormName !== normName && !artistNameToKey[fullNormName]) {
        artistNameToKey[fullNormName] = key;
      }
      artistKeyToMbid[key] = cleanMbid;
    } else if (normName && artistNameToKey[normName]) {
      key = artistNameToKey[normName];
    } else if (fullNormName && artistNameToKey[fullNormName]) {
      key = artistNameToKey[fullNormName];
    } else if (normName) {
      key = 'name:' + normName;
      artistNameToKey[normName] = key;
    } else if (fullNormName) {
      key = 'name:' + fullNormName;
      artistNameToKey[fullNormName] = key;
    }

    if (key && primaryName && !artistKeyToName[key]) {
      artistKeyToName[key] = primaryName;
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
      (Array.isArray(item.artistMbids) && item.artistMbids.length > 0 ? item.artistMbids[0] : null) ||
      (Array.isArray(item.artistCredits) && item.artistCredits.length > 0 && item.artistCredits[0].mbid
        ? item.artistCredits[0].mbid
        : null);
    const rawName =
      (Array.isArray(item.artistCredits) && item.artistCredits.length > 0 && item.artistCredits[0].name
        ? item.artistCredits[0].name
        : '') ||
      item.artistName ||
      item.artist_name ||
      item.artist ||
      (typeof item.artists === 'string' ? deezer.extractPrimaryArtist(item.artists) : '');
    return registerArtist(rawName, mbid);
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
  const primary = deezer.extractPrimaryArtist(artistName || '') || (artistName || '');
  return deezer.normalizeArtist(primary) + '::' + deezer.normalizeTitle(trackTitle || '');
}

function buildAlbumSignature(artistName, albumTitle) {
  const primary = deezer.extractPrimaryArtist(artistName || '') || (artistName || '');
  return deezer.normalizeArtist(primary) + '::' + deezer.normalizeTitle(albumTitle || '');
}

function enrichTrackListWithDeezer(ctx, tracks, budgetState, maxNewLookups, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const fetchIsrc = opts.fetchIsrc !== false;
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
      { fetchIsrc: fetchIsrc }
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

function mergeTagListIntoMeta(targetList, incoming) {
  if (!Array.isArray(incoming) || incoming.length === 0) {
    return;
  }
  const byName = Object.create(null);
  for (let i = 0; i < targetList.length; i += 1) {
    const item = targetList[i];
    const key = typeof item === 'string' ? item.toLowerCase() : String(item && item.name || '').toLowerCase();
    if (key) {
      byName[key] = item;
    }
  }
  for (let i = 0; i < incoming.length; i += 1) {
    const raw = incoming[i];
    const name = typeof raw === 'string' ? raw.trim() : cleanString(raw && raw.name ? raw.name : '');
    if (!name) {
      continue;
    }
    const key = name.toLowerCase();
    const count = typeof raw === 'object' && raw && Number.isFinite(Number(raw.count)) ? Number(raw.count) : 1;
    const isGenre = typeof raw === 'object' && raw && raw.isGenre !== undefined ? Boolean(raw.isGenre) : undefined;
    if (!byName[key]) {
      const entry = { name: name, count: count };
      if (isGenre !== undefined) {
        entry.isGenre = isGenre;
      }
      targetList.push(entry);
      byName[key] = entry;
    } else if (typeof byName[key] === 'object') {
      if (count > (byName[key].count || 0)) {
        byName[key].count = count;
      }
      if (isGenre === true) {
        byName[key].isGenre = true;
      }
    }
  }
}

function hasAnyDirectTags(metaObj) {
  if (!metaObj || typeof metaObj !== 'object') {
    return false;
  }
  return (
    (Array.isArray(metaObj.genres) && metaObj.genres.length > 0) ||
    (Array.isArray(metaObj.tags) && metaObj.tags.length > 0) ||
    (Array.isArray(metaObj.deezerGenres) && metaObj.deezerGenres.length > 0)
  );
}

function extractCanonicalTagNames(metaObj) {
  if (!metaObj || typeof metaObj !== 'object') {
    return [];
  }
  const raw = [];
  if (Array.isArray(metaObj.genres)) {
    for (let i = 0; i < metaObj.genres.length; i += 1) {
      const g = metaObj.genres[i];
      raw.push(typeof g === 'string' ? { name: g, weight: 1.2, isGenre: true } : Object.assign({}, g, { isGenre: true }));
    }
  }
  if (Array.isArray(metaObj.tags)) {
    for (let i = 0; i < metaObj.tags.length; i += 1) {
      const t = metaObj.tags[i];
      raw.push(typeof t === 'string' ? { name: t, weight: 1 } : t);
    }
  }
  if (Array.isArray(metaObj.deezerGenres)) {
    for (let i = 0; i < metaObj.deezerGenres.length; i += 1) {
      raw.push({ name: metaObj.deezerGenres[i], weight: 1, source: 'deezer' });
    }
  }
  const sanitized = taxonomy.sanitizeWeightedTags(raw);
  return sanitized.tags.map(function (t) {
    return t.name;
  });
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
    if (typeof ctx.flushCacheIndex === 'function') {
      ctx.flushCacheIndex();
    }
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

  // 2. Canonical key registry (pass 1: register MBIDs from stats, listens & collaborator credits)
  const keys = createKeyRegistry();
  const artistMbidToKey = Object.create(null);

  function trackArtistMbid(key, mbid) {
    if (key && isUuid(mbid)) {
      const cleanMbid = mbid.trim().toLowerCase();
      artistMbidToKey[cleanMbid] = key;
      keys.artistKeyToMbid[key] = cleanMbid;
    }
  }

  for (let i = 0; i < topArtistsAll.length; i += 1) {
    const k = keys.registerArtist(topArtistsAll[i].artistName, topArtistsAll[i].artistMbid);
    trackArtistMbid(k, topArtistsAll[i].artistMbid);
  }
  for (let i = 0; i < topArtistsMonth.length; i += 1) {
    const k = keys.registerArtist(topArtistsMonth[i].artistName, topArtistsMonth[i].artistMbid);
    trackArtistMbid(k, topArtistsMonth[i].artistMbid);
  }
  for (let i = 0; i < listens.length; i += 1) {
    const l = listens[i];
    const mbid = Array.isArray(l.artistMbids) && l.artistMbids.length > 0 ? l.artistMbids[0] : null;
    const primaryName =
      Array.isArray(l.artistCredits) && l.artistCredits.length > 0 && l.artistCredits[0].name
        ? l.artistCredits[0].name
        : l.artistName;
    const k = keys.registerArtist(primaryName, mbid);
    trackArtistMbid(k, mbid);
    if (Array.isArray(l.artistCredits)) {
      for (let c = 0; c < l.artistCredits.length; c += 1) {
        const cred = l.artistCredits[c];
        if (cred && (cred.name || cred.mbid)) {
          const ck = keys.registerArtist(cred.name || '', cred.mbid || null);
          trackArtistMbid(ck, cred.mbid);
        }
      }
    }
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
  const artistStats = Object.create(null);
  const albumPlayStats = Object.create(null);
  const trackPlayStats = Object.create(null);
  const knownTrackSigs = new Set();
  const knownArtistKeys = new Set();
  const recentArtistKeys = new Set();
  const artistSampleTitles = Object.create(null); // artistKey -> sample titles for script detection

  function ensureArtistStat(artistKey, name, mbid) {
    if (!artistKey) {
      return null;
    }
    const displayName = cleanString(deezer.extractPrimaryArtist(name || '') || name || '');
    if (!artistStats[artistKey]) {
      artistStats[artistKey] = {
        key: artistKey,
        name: displayName || keys.artistKeyToName[artistKey] || 'Artista desconocido',
        mbid: isUuid(mbid) ? mbid.toLowerCase() : (keys.artistKeyToMbid[artistKey] || null),
        playCount: 0,
        decayedWeight: 0,
        recentWeight: 0,
      };
    } else {
      if (!artistStats[artistKey].mbid && isUuid(mbid)) {
        artistStats[artistKey].mbid = mbid.toLowerCase();
      }
      if (artistStats[artistKey].name === 'Artista desconocido' && displayName) {
        artistStats[artistKey].name = displayName;
      }
    }
    trackArtistMbid(artistKey, artistStats[artistKey].mbid);
    return artistStats[artistKey];
  }

  function recordSampleTitle(artistKey, title) {
    if (!artistKey || !title) {
      return;
    }
    if (!artistSampleTitles[artistKey]) {
      artistSampleTitles[artistKey] = [];
    }
    if (artistSampleTitles[artistKey].length < 5 && artistSampleTitles[artistKey].indexOf(title) === -1) {
      artistSampleTitles[artistKey].push(title);
    }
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
      if (l.trackName) {
        recordSampleTitle(artistKey, l.trackName);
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
          artistMbids: Array.isArray(l.artistMbids) ? l.artistMbids.slice() : [],
          artistCredits: Array.isArray(l.artistCredits) ? l.artistCredits.slice() : [],
          albumName: l.releaseName || '',
          albumKey: albumKey,
          recordingMbid: l.recordingMbid || null,
          releaseGroupMbid: l.releaseGroupMbid || null,
          isrc: l.isrc || '',
          durationMs: l.durationMs || 0,
          userTags: Array.isArray(l.userTags) ? l.userTags.slice() : [],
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

  // 4. Session segmentation, album affinity & fatigue (PPMI built after content vectors for content gating)
  const userSessions = sessions.segmentSessions(listens, sessions.DEFAULT_SESSION_GAP_SECONDS);
  const albumAffinity = sessions.computeAlbumAffinity(userSessions, {
    albumKeyExtractor: keys.resolveAlbumKey,
    trackKeyExtractor: keys.resolveTrackKey,
  });
  const fatigueScores = sessions.computeFatigueScores(listens, nowTs, 7, {
    trackKeyExtractor: keys.resolveTrackKey,
    albumKeyExtractor: keys.resolveAlbumKey,
    artistKeyExtractor: keys.resolveArtistKey,
  });

  const rankedUserArtists = Object.keys(artistStats)
    .map(function (k) {
      return artistStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  const rankedUserAlbums = Object.keys(albumPlayStats)
    .map(function (k) {
      return albumPlayStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  const sortedHistoryTracks = Object.keys(trackPlayStats)
    .map(function (k) {
      return trackPlayStats[k];
    })
    .sort(function (a, b) {
      return b.decayedWeight - a.decayedWeight;
    });

  // 5. Multi-Level High-Coverage Enrichment (LB Bulk -> MB fallback -> Deezer genreMap/albums)
  // Metadata stores:
  //   artistMetaByKey[key] = { genres: [], tags: [], deezerGenres: [], area, type, beginYear, deezerArtistId, mbid }
  //   artistReleaseYears[key] = [year, ...] (strictly actual release years from recordings/RGs/Deezer albums)
  //   recordingMetaByMbid[recMbid] = normalized LB recording bulk entry
  //   rgMetaByMbid[rgMbid] = { genres, tags, deezerGenres, releaseYear, firstReleaseDate }
  //   albumMetaByKey[albKey] = { genres, tags, deezerGenres, releaseYear, firstReleaseDate }
  const artistMetaByKey = Object.create(null);
  const artistReleaseYears = Object.create(null);
  const recordingMetaByMbid = Object.create(null);
  const rgMetaByMbid = Object.create(null);
  const albumMetaByKey = Object.create(null);

  function ensureArtistMeta(artistKey, mbid) {
    if (!artistKey) {
      return null;
    }
    if (!artistMetaByKey[artistKey]) {
      artistMetaByKey[artistKey] = {
        genres: [],
        tags: [],
        deezerGenres: [],
        area: null,
        type: null,
        beginYear: null,
        deezerArtistId: null,
        mbid: isUuid(mbid) ? mbid.toLowerCase() : (keys.artistKeyToMbid[artistKey] || null),
      };
    } else if (!artistMetaByKey[artistKey].mbid && isUuid(mbid)) {
      artistMetaByKey[artistKey].mbid = mbid.toLowerCase();
    }
    return artistMetaByKey[artistKey];
  }

  function recordArtistReleaseYear(artistKey, rawYear) {
    if (!artistKey) {
      return;
    }
    const y = extractValidReleaseYear(rawYear);
    if (y === null) {
      return;
    }
    if (!artistReleaseYears[artistKey]) {
      artistReleaseYears[artistKey] = [];
    }
    artistReleaseYears[artistKey].push(y);
  }

  function ensureRgMeta(rgMbid, albKey) {
    let target = null;
    if (rgMbid && rgMetaByMbid[rgMbid]) {
      target = rgMetaByMbid[rgMbid];
    } else if (albKey && albumMetaByKey[albKey]) {
      target = albumMetaByKey[albKey];
    } else {
      target = {
        genres: [],
        tags: [],
        deezerGenres: [],
        releaseYear: null,
        firstReleaseDate: '',
      };
    }
    if (rgMbid) {
      rgMetaByMbid[rgMbid] = target;
    }
    if (albKey) {
      albumMetaByKey[albKey] = target;
    }
    return target;
  }

  function applyLbBulkArtistMeta(artMeta, fallbackKey) {
    if (!artMeta || typeof artMeta !== 'object') {
      return null;
    }
    const mbid = isUuid(artMeta.mbid) ? artMeta.mbid.toLowerCase() : null;
    const key =
      (mbid && artistMbidToKey[mbid]) ||
      fallbackKey ||
      keys.registerArtist(artMeta.name || '', mbid);
    if (!key) {
      return null;
    }
    trackArtistMbid(key, mbid);
    const meta = ensureArtistMeta(key, mbid);
    if (Array.isArray(artMeta.genres) && artMeta.genres.length > 0) {
      mergeTagListIntoMeta(meta.genres, artMeta.genres);
    }
    if (Array.isArray(artMeta.tags) && artMeta.tags.length > 0) {
      mergeTagListIntoMeta(meta.tags, artMeta.tags);
    }
    if (!meta.area && artMeta.area) {
      meta.area = artMeta.area;
    }
    if (!meta.type && artMeta.type) {
      meta.type = artMeta.type;
    }
    if (!meta.beginYear && artMeta.beginYear) {
      meta.beginYear = extractValidReleaseYear(artMeta.beginYear);
    }
    if (!meta.deezerArtistId && artMeta.deezerArtistId) {
      meta.deezerArtistId = String(artMeta.deezerArtistId);
    }
    return key;
  }

  function splitTypedTags(list) {
    const genres = [];
    const tags = [];
    if (!Array.isArray(list)) {
      return { genres: genres, tags: tags };
    }
    for (let i = 0; i < list.length; i += 1) {
      const item = list[i];
      if (!item || typeof item !== 'object' || !item.name) {
        continue;
      }
      if (item.isGenre) {
        genres.push(item);
      } else {
        tags.push(item);
      }
    }
    return { genres: genres, tags: tags };
  }

  // Step 5.1 — ListenBrainz Bulk Recording Metadata (top ~100 listened + top ~50 CF recordings)
  const bulkRecMbidSet = new Set();
  const bulkRecMbids = [];
  for (let i = 0; i < sortedHistoryTracks.length && bulkRecMbids.length < 100; i += 1) {
    const rMbid = sortedHistoryTracks[i].recordingMbid;
    if (isUuid(rMbid)) {
      const low = rMbid.toLowerCase();
      if (!bulkRecMbidSet.has(low)) {
        bulkRecMbidSet.add(low);
        bulkRecMbids.push(low);
      }
    }
  }
  let cfRecAdded = 0;
  for (let i = 0; i < cfRecs.length && cfRecAdded < 50; i += 1) {
    const rMbid = cfRecs[i].recordingMbid;
    if (isUuid(rMbid)) {
      const low = rMbid.toLowerCase();
      if (!bulkRecMbidSet.has(low)) {
        bulkRecMbidSet.add(low);
        bulkRecMbids.push(low);
        cfRecAdded += 1;
      }
    }
  }

  const extraArtistMbidsFromBulk = [];
  const recBulkMap =
    bulkRecMbids.length > 0
      ? listenbrainz.fetchRecordingMetadataBulk(ctx, bulkRecMbids, { bypassCache: bypassCache })
      : {};

  const recBulkKeys = Object.keys(recBulkMap);
  for (let i = 0; i < recBulkKeys.length; i += 1) {
    const rMbid = recBulkKeys[i].toLowerCase();
    const recMeta = recBulkMap[recBulkKeys[i]];
    if (!recMeta || typeof recMeta !== 'object') {
      continue;
    }
    recordingMetaByMbid[rMbid] = recMeta;
    const recYear = extractValidReleaseYear(recMeta.releaseYear);
    const rgMbid = isUuid(recMeta.releaseGroupMbid) ? recMeta.releaseGroupMbid.toLowerCase() : null;

    // Register artists returned in recording metadata & associate actual releaseYear
    let primaryArtKey = null;
    if (Array.isArray(recMeta.artists)) {
      for (let aIdx = 0; aIdx < recMeta.artists.length; aIdx += 1) {
        const ra = recMeta.artists[aIdx];
        if (!ra || (!ra.name && !ra.mbid)) {
          continue;
        }
        const ak = keys.registerArtist(ra.name || '', ra.mbid || null);
        if (aIdx === 0) {
          primaryArtKey = ak;
        }
        if (ak) {
          trackArtistMbid(ak, ra.mbid);
          const meta = ensureArtistMeta(ak, ra.mbid);
          if (!meta.area && ra.area) {
            meta.area = ra.area;
          }
          if (!meta.type && ra.type) {
            meta.type = ra.type;
          }
          if (!meta.deezerArtistId && ra.deezerArtistId) {
            meta.deezerArtistId = String(ra.deezerArtistId);
          }
          if (ra.mbid) {
            extraArtistMbidsFromBulk.push(String(ra.mbid).toLowerCase());
          }
          if (recYear !== null) {
            recordArtistReleaseYear(ak, recYear);
          }
          // Recording's artistTags serve as initial artist metadata (merged with artist bulk below)
          if (aIdx === 0 && Array.isArray(recMeta.artistTags) && recMeta.artistTags.length > 0) {
            const split = splitTypedTags(recMeta.artistTags);
            mergeTagListIntoMeta(meta.genres, split.genres);
            mergeTagListIntoMeta(meta.tags, split.tags);
          }
        }
      }
    }

    // Store release-group metadata from recording bulk response
    if (rgMbid || recMeta.releaseName) {
      const albKey = recMeta.releaseName
        ? keys.registerAlbum(recMeta.releaseName, primaryArtKey, rgMbid)
        : rgMbid;
      const rgTarget = ensureRgMeta(rgMbid, albKey);
      if (recYear !== null && !rgTarget.releaseYear) {
        rgTarget.releaseYear = recYear;
        if (!rgTarget.firstReleaseDate) {
          rgTarget.firstReleaseDate = String(recYear);
        }
      }
      if (Array.isArray(recMeta.releaseGroupTags) && recMeta.releaseGroupTags.length > 0) {
        const splitRg = splitTypedTags(recMeta.releaseGroupTags);
        mergeTagListIntoMeta(rgTarget.genres, splitRg.genres);
        mergeTagListIntoMeta(rgTarget.tags, splitRg.tags);
      }
    }
  }

  // Step 5.2 — ListenBrainz Bulk Artist Metadata (up to ~125 unique user + collaborator + CF artist MBIDs)
  const bulkArtistMbids = [];
  const seenBulkArtistMbids = new Set();

  function pushBulkArtistMbid(mbid) {
    if (!isUuid(mbid) || bulkArtistMbids.length >= 125) {
      return;
    }
    const low = mbid.trim().toLowerCase();
    if (!seenBulkArtistMbids.has(low)) {
      seenBulkArtistMbids.add(low);
      bulkArtistMbids.push(low);
    }
  }

  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    pushBulkArtistMbid(rankedUserArtists[i].mbid);
  }
  for (let i = 0; i < sortedHistoryTracks.length; i += 1) {
    const mbids = sortedHistoryTracks[i].artistMbids;
    if (Array.isArray(mbids)) {
      for (let j = 0; j < mbids.length; j += 1) {
        pushBulkArtistMbid(mbids[j]);
      }
    }
  }
  for (let i = 0; i < cfRecs.length; i += 1) {
    const mbids = cfRecs[i].artistMbids;
    if (Array.isArray(mbids) && mbids.length > 0) {
      pushBulkArtistMbid(mbids[0]);
    }
  }
  for (let i = 0; i < extraArtistMbidsFromBulk.length; i += 1) {
    pushBulkArtistMbid(extraArtistMbidsFromBulk[i]);
  }

  if (bulkArtistMbids.length > 0) {
    const artistBulkMap = listenbrainz.fetchArtistMetadataBulk(ctx, bulkArtistMbids, {
      bypassCache: bypassCache,
    });
    const abKeys = Object.keys(artistBulkMap);
    for (let i = 0; i < abKeys.length; i += 1) {
      applyLbBulkArtistMeta(artistBulkMap[abKeys[i]], null);
    }
  }

  // Step 5.3 — ListenBrainz Bulk Release-Group Metadata (up to ~50 RGs missing dates/tags)
  const bulkRgMbids = [];
  const seenBulkRgMbids = new Set();

  function pushBulkRgMbid(rgMbid) {
    if (!isUuid(rgMbid) || bulkRgMbids.length >= 50) {
      return;
    }
    const low = rgMbid.trim().toLowerCase();
    if (seenBulkRgMbids.has(low)) {
      return;
    }
    const existing = rgMetaByMbid[low];
    if (existing && existing.releaseYear && hasAnyDirectTags(existing)) {
      return;
    }
    seenBulkRgMbids.add(low);
    bulkRgMbids.push(low);
  }

  for (let i = 0; i < rankedUserAlbums.length; i += 1) {
    pushBulkRgMbid(rankedUserAlbums[i].releaseGroupMbid);
  }
  for (let i = 0; i < sortedHistoryTracks.length; i += 1) {
    pushBulkRgMbid(sortedHistoryTracks[i].releaseGroupMbid);
  }
  for (let i = 0; i < cfRecs.length; i += 1) {
    pushBulkRgMbid(cfRecs[i].releaseGroupMbid);
  }

  if (bulkRgMbids.length > 0) {
    const rgBulkMap = listenbrainz.fetchReleaseGroupMetadataBulk(ctx, bulkRgMbids, {
      bypassCache: bypassCache,
    });
    const rgKeys = Object.keys(rgBulkMap);
    for (let i = 0; i < rgKeys.length; i += 1) {
      const rgMbid = rgKeys[i].toLowerCase();
      const rgMeta = rgBulkMap[rgKeys[i]];
      if (!rgMeta || typeof rgMeta !== 'object') {
        continue;
      }
      const rgYear = extractValidReleaseYear(rgMeta.releaseYear);
      let primaryArtKey = null;
      if (Array.isArray(rgMeta.artists) && rgMeta.artists.length > 0) {
        const ra = rgMeta.artists[0];
        primaryArtKey = keys.registerArtist(ra.name || '', ra.mbid || null);
        if (primaryArtKey) {
          trackArtistMbid(primaryArtKey, ra.mbid);
          const aMeta = ensureArtistMeta(primaryArtKey, ra.mbid);
          if (!aMeta.area && ra.area) {
            aMeta.area = ra.area;
          }
          if (!aMeta.type && ra.type) {
            aMeta.type = ra.type;
          }
          if (!aMeta.deezerArtistId && ra.deezerArtistId) {
            aMeta.deezerArtistId = String(ra.deezerArtistId);
          }
          if (rgYear !== null) {
            recordArtistReleaseYear(primaryArtKey, rgYear);
          }
          if (!hasAnyDirectTags(aMeta) && Array.isArray(rgMeta.artistTags) && rgMeta.artistTags.length > 0) {
            const splitArt = splitTypedTags(rgMeta.artistTags);
            mergeTagListIntoMeta(aMeta.genres, splitArt.genres);
            mergeTagListIntoMeta(aMeta.tags, splitArt.tags);
          }
        }
      }
      const albKey = rgMeta.name ? keys.registerAlbum(rgMeta.name, primaryArtKey, rgMbid) : rgMbid;
      const rgTarget = ensureRgMeta(rgMbid, albKey);
      if (rgYear !== null && !rgTarget.releaseYear) {
        rgTarget.releaseYear = rgYear;
        if (!rgTarget.firstReleaseDate) {
          rgTarget.firstReleaseDate = String(rgYear);
        }
      }
      if (Array.isArray(rgMeta.genres) && rgMeta.genres.length > 0) {
        mergeTagListIntoMeta(rgTarget.genres, rgMeta.genres);
      }
      if (Array.isArray(rgMeta.tags) && rgMeta.tags.length > 0) {
        mergeTagListIntoMeta(rgTarget.tags, rgMeta.tags);
      }
      // If artist still has no direct tags, associate their OWN album's tags (never another artist's)
      if (primaryArtKey && !hasAnyDirectTags(artistMetaByKey[primaryArtKey]) && hasAnyDirectTags(rgTarget)) {
        const aMeta = ensureArtistMeta(primaryArtKey, null);
        mergeTagListIntoMeta(aMeta.genres, rgTarget.genres);
        mergeTagListIntoMeta(aMeta.tags, rgTarget.tags);
      }
    }
  }

  // Step 5.4 — MusicBrainz Fallback strictly for unmapped / no-MBID artists & missing release-groups
  const mbBudget = musicbrainz.createRequestBudget({
    maxRequests: 14,
    minIntervalMs: 1050,
    maxElapsedMs: 22000,
  });

  const newlyResolvedMbids = [];
  const maxMbArtistsCheck = Math.min(rankedUserArtists.length, 16);
  for (let i = 0; i < maxMbArtistsCheck && mbBudget.used < mbBudget.maxRequests; i += 1) {
    const a = rankedUserArtists[i];
    const existing = artistMetaByKey[a.key];
    const hasTags = hasAnyDirectTags(existing);
    const hasMbid = Boolean(a.mbid);
    if (hasTags && hasMbid) {
      continue;
    }
    const meta = musicbrainz.getArtistMetadata(
      ctx,
      { mbid: a.mbid, name: a.name },
      { budget: mbBudget }
    );
    if (meta) {
      const resolvedMbid = isUuid(meta.mbid)
        ? String(meta.mbid).toLowerCase()
        : (a.mbid ? String(a.mbid).toLowerCase() : null);
      const target = ensureArtistMeta(a.key, resolvedMbid);
      if (Array.isArray(meta.genres) && meta.genres.length > 0) {
        mergeTagListIntoMeta(target.genres, meta.genres);
      }
      const userTagsList = Array.isArray(meta.userTags)
        ? meta.userTags
        : (Array.isArray(meta.tags) ? meta.tags : []);
      if (userTagsList.length > 0) {
        mergeTagListIntoMeta(target.tags, userTagsList);
      }
      if (!target.area && (meta.area || meta.country)) {
        target.area = meta.area || meta.country;
      }
      if (!target.type && meta.type) {
        target.type = meta.type;
      }
      if (!target.beginYear && meta.beginYear) {
        target.beginYear = extractValidReleaseYear(meta.beginYear);
      }
      if (resolvedMbid) {
        trackArtistMbid(a.key, resolvedMbid);
        if (!a.mbid) {
          a.mbid = resolvedMbid;
        }
        if (!hasAnyDirectTags(target) || meta.fromSearch) {
          newlyResolvedMbids.push(resolvedMbid);
        }
      }
    }
  }

  // Upgrade any MB search-resolved artist MBIDs via 1 fast LB artist bulk GET
  if (newlyResolvedMbids.length > 0) {
    const upgradedMap = listenbrainz.fetchArtistMetadataBulk(ctx, newlyResolvedMbids, {
      bypassCache: bypassCache,
    });
    const upKeys = Object.keys(upgradedMap);
    for (let i = 0; i < upKeys.length; i += 1) {
      applyLbBulkArtistMeta(upgradedMap[upKeys[i]], null);
    }
  }

  // Enrich top release-groups missing dates/tags with remaining MB budget (up to 6)
  for (let i = 0; i < Math.min(rankedUserAlbums.length, 6) && mbBudget.used < mbBudget.maxRequests; i += 1) {
    const alb = rankedUserAlbums[i];
    const existingRg = (alb.releaseGroupMbid && rgMetaByMbid[alb.releaseGroupMbid.toLowerCase()]) || albumMetaByKey[alb.key];
    if (existingRg && existingRg.releaseYear && hasAnyDirectTags(existingRg)) {
      continue;
    }
    const meta = musicbrainz.getReleaseGroupMetadata(
      ctx,
      { mbid: alb.releaseGroupMbid, artist: alb.artistName, title: alb.title },
      { budget: mbBudget }
    );
    if (meta) {
      const rgMbid = isUuid(meta.mbid)
        ? String(meta.mbid).toLowerCase()
        : (alb.releaseGroupMbid ? String(alb.releaseGroupMbid).toLowerCase() : null);
      const rgTarget = ensureRgMeta(rgMbid, alb.key);
      const rgYear = extractValidReleaseYear(meta.year || meta.firstReleaseDate);
      if (rgYear !== null && !rgTarget.releaseYear) {
        rgTarget.releaseYear = rgYear;
      }
      if (meta.firstReleaseDate && !rgTarget.firstReleaseDate) {
        rgTarget.firstReleaseDate = meta.firstReleaseDate;
      }
      if (Array.isArray(meta.genres) && meta.genres.length > 0) {
        mergeTagListIntoMeta(rgTarget.genres, meta.genres);
      }
      const rgUserTags = Array.isArray(meta.userTags)
        ? meta.userTags
        : (Array.isArray(meta.tags) ? meta.tags : []);
      if (rgUserTags.length > 0) {
        mergeTagListIntoMeta(rgTarget.tags, rgUserTags);
      }
      if (alb.artistKey) {
        if (rgYear !== null) {
          recordArtistReleaseYear(alb.artistKey, rgYear);
        }
        const aMeta = ensureArtistMeta(alb.artistKey, null);
        if (!hasAnyDirectTags(aMeta) && hasAnyDirectTags(rgTarget)) {
          mergeTagListIntoMeta(aMeta.genres, rgTarget.genres);
          mergeTagListIntoMeta(aMeta.tags, rgTarget.tags);
        }
      }
    }
  }

  // Step 5.5 — Deezer genreMap + getArtistAlbums fallback for artists missing genre tags or release years
  const dzGenreMap = deezer.getGenreMap(ctx, { bypassCache: bypassCache });

  function extractDeezerAlbumGenres(dzAlb) {
    const out = [];
    const seen = new Set();
    if (!dzAlb || typeof dzAlb !== 'object') {
      return out;
    }
    if (dzAlb.genreId && dzGenreMap[String(dzAlb.genreId)]) {
      const mapped = cleanString(dzGenreMap[String(dzAlb.genreId)]);
      if (mapped && mapped.toLowerCase() !== 'all' && !seen.has(mapped.toLowerCase())) {
        seen.add(mapped.toLowerCase());
        out.push(mapped);
      }
    }
    if (Array.isArray(dzAlb.genres)) {
      for (let i = 0; i < dzAlb.genres.length; i += 1) {
        const g = cleanString(dzAlb.genres[i]);
        if (g && g.toLowerCase() !== 'all' && !seen.has(g.toLowerCase())) {
          seen.add(g.toLowerCase());
          out.push(g);
        }
      }
    }
    return out;
  }

  function enrichArtistFromDeezerAlbums(artistKey, artistName, existingDzId, fetchDetailIfNeeded) {
    const dzAlbs = deezer.getArtistAlbums(ctx, artistName, 4, {
      recordType: 'album',
      artistId: existingDzId || undefined,
    });
    if (!Array.isArray(dzAlbs) || dzAlbs.length === 0) {
      return dzAlbs || [];
    }
    const aMeta = ensureArtistMeta(artistKey, null);
    const collectedGenres = [];
    const seenG = new Set();

    for (let j = 0; j < dzAlbs.length; j += 1) {
      const dzAlb = dzAlbs[j];
      if (!aMeta.deezerArtistId && dzAlb.artistId) {
        aMeta.deezerArtistId = String(dzAlb.artistId);
      }
      const albYear = extractValidReleaseYear(dzAlb.year || dzAlb.releaseDate);
      if (albYear !== null) {
        recordArtistReleaseYear(artistKey, albYear);
      }
      const albGenres = extractDeezerAlbumGenres(dzAlb);
      for (let g = 0; g < albGenres.length; g += 1) {
        const low = albGenres[g].toLowerCase();
        if (!seenG.has(low)) {
          seenG.add(low);
          collectedGenres.push(albGenres[g]);
        }
      }
      if (dzAlb.title) {
        const albKey = keys.registerAlbum(dzAlb.title, artistKey, null);
        if (albKey) {
          const rgTarget = ensureRgMeta(null, albKey);
          if (albYear !== null && !rgTarget.releaseYear) {
            rgTarget.releaseYear = albYear;
            if (!rgTarget.firstReleaseDate && dzAlb.releaseDate) {
              rgTarget.firstReleaseDate = dzAlb.releaseDate;
            }
          }
          for (let g = 0; g < albGenres.length; g += 1) {
            if (rgTarget.deezerGenres.indexOf(albGenres[g]) === -1) {
              rgTarget.deezerGenres.push(albGenres[g]);
            }
          }
        }
      }
    }

    // If genreMap didn't resolve any genre on album list, fetch /album/{id} directly (no redundant searchAlbum!)
    if (collectedGenres.length === 0 && fetchDetailIfNeeded && dzAlbs[0] && dzAlbs[0].albumId) {
      const dzDetail = deezer.getAlbumById(ctx, dzAlbs[0].albumId);
      if (dzDetail) {
        const detailYear = extractValidReleaseYear(dzDetail.year || dzDetail.releaseDate);
        if (detailYear !== null) {
          recordArtistReleaseYear(artistKey, detailYear);
        }
        const detailGenres = extractDeezerAlbumGenres(dzDetail);
        for (let g = 0; g < detailGenres.length; g += 1) {
          const low = detailGenres[g].toLowerCase();
          if (!seenG.has(low)) {
            seenG.add(low);
            collectedGenres.push(detailGenres[g]);
          }
        }
      }
    }

    for (let g = 0; g < collectedGenres.length; g += 1) {
      if (aMeta.deezerGenres.indexOf(collectedGenres[g]) === -1) {
        aMeta.deezerGenres.push(collectedGenres[g]);
      }
    }
    return dzAlbs;
  }

  let dzFallbackCount = 0;
  for (let i = 0; i < Math.min(rankedUserArtists.length, 14) && dzFallbackCount < 8; i += 1) {
    const a = rankedUserArtists[i];
    const existing = artistMetaByKey[a.key];
    const hasTags = hasAnyDirectTags(existing);
    const hasYears = Boolean(artistReleaseYears[a.key] && artistReleaseYears[a.key].length > 0);
    if (hasTags && (hasYears || i >= 8)) {
      continue;
    }
    dzFallbackCount += 1;
    enrichArtistFromDeezerAlbums(
      a.key,
      a.name,
      existing && existing.deezerArtistId ? existing.deezerArtistId : null,
      !hasTags
    );
  }

  // Step 5.6 — Honest Era Extraction Helper (NEVER use artist.beginYear for Person!)
  function getArtistHonestReleaseYears(artistKey) {
    const actual = artistReleaseYears[artistKey];
    if (Array.isArray(actual) && actual.length > 0) {
      return actual;
    }
    const meta = artistMetaByKey[artistKey];
    if (
      meta &&
      typeof meta.type === 'string' &&
      meta.type.toLowerCase() === 'group' &&
      meta.beginYear
    ) {
      const y = extractValidReleaseYear(meta.beginYear);
      if (y !== null) {
        return [y];
      }
    }
    return [];
  }

  // 6. Build Pure Musical Feature Documents & Block-Normalized Vectors (ZERO PPMI inheritance, ZERO co:*!)
  const featureDocs = [];
  const entityTagsForNaming = Object.create(null);
  const entityYearsForNaming = Object.create(null);
  const seenFeatureIds = new Set();

  function buildArtistRawDoc(artistKey) {
    const meta = artistMetaByKey[artistKey] || null;
    if (!meta || !hasAnyDirectTags(meta)) {
      return {};
    }
    const years = getArtistHonestReleaseYears(artistKey);
    const medianYr = computeMedianYear(years);
    const nameForScript =
      (keys.artistKeyToName[artistKey] || '') +
      ' ' +
      (Array.isArray(artistSampleTitles[artistKey]) ? artistSampleTitles[artistKey].join(' ') : '');

    return vectors.buildEntityFeatureDoc({
      genres: meta.genres,
      tags: meta.tags,
      deezerGenres: meta.deezerGenres,
      releaseYear: medianYr,
      area: meta.area || null,
      textForScript: nameForScript.trim() || null,
    });
  }

  function registerArtistDocForVectorization(artistKey) {
    if (!artistKey || seenFeatureIds.has(artistKey)) {
      return;
    }
    seenFeatureIds.add(artistKey);
    const rawDoc = buildArtistRawDoc(artistKey);
    featureDocs.push({ id: artistKey, tokens: rawDoc });

    const meta = artistMetaByKey[artistKey];
    if (meta && hasAnyDirectTags(meta)) {
      const canonNames = extractCanonicalTagNames(meta);
      if (canonNames.length > 0) {
        const namingMap = {};
        for (let t = 0; t < canonNames.length; t += 1) {
          namingMap[canonNames[t]] = (namingMap[canonNames[t]] || 0) + 1;
        }
        entityTagsForNaming[artistKey] = namingMap;
      }
    }
    const honestYears = getArtistHonestReleaseYears(artistKey);
    if (honestYears.length > 0) {
      entityYearsForNaming[artistKey] = honestYears.slice();
    }
  }

  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    registerArtistDocForVectorization(rankedUserArtists[i].key);
  }
  // Also vectorize any collaborator / CF artists already enriched in artistMetaByKey
  const enrichedArtistKeys = Object.keys(artistMetaByKey);
  for (let i = 0; i < enrichedArtistKeys.length; i += 1) {
    registerArtistDocForVectorization(enrichedArtistKeys[i]);
  }

  const blockTfidf = vectors.buildBlockNormalizedVectors(featureDocs, {
    sublinearTf: true,
    maxDfRatio: 0.85,
  });
  const entityVectors = blockTfidf.vectors;
  const globalTagDf = blockTfidf.df;
  const globalIdf = blockTfidf.idf;
  const idfDocCount = Math.max(1, blockTfidf.docCount);

  function getArtistVector(artistKey) {
    if (artistKey && entityVectors[artistKey] && vectors.hasGenreFeatures(entityVectors[artistKey])) {
      return entityVectors[artistKey];
    }
    return {};
  }

  // Helper: Build track-level / collaborator-blended vector (NEVER falls back to globalUserCentroid!)
  function buildTrackVector(params) {
    const p = params || {};
    const primaryVec = getArtistVector(p.artistKey);

    // Collaborator blending: 0.70 primary + 0.30 featured artists when known
    let artistVec = primaryVec;
    const featVecs = [];
    if (Array.isArray(p.artistMbids) && p.artistMbids.length > 1) {
      for (let i = 1; i < p.artistMbids.length; i += 1) {
        const fMbid = String(p.artistMbids[i] || '').toLowerCase();
        const fKey = artistMbidToKey[fMbid] || fMbid;
        const fv = getArtistVector(fKey);
        if (vectors.hasGenreFeatures(fv)) {
          featVecs.push(fv);
        }
      }
    } else if (Array.isArray(p.artistCredits) && p.artistCredits.length > 1) {
      for (let i = 1; i < p.artistCredits.length; i += 1) {
        const cred = p.artistCredits[i];
        if (!cred) {
          continue;
        }
        const fKey = keys.registerArtist(cred.name || '', cred.mbid || null);
        const fv = getArtistVector(fKey);
        if (vectors.hasGenreFeatures(fv)) {
          featVecs.push(fv);
        }
      }
    }
    if (featVecs.length > 0) {
      const featCentroid = vectors.centroid(featVecs);
      if (vectors.hasGenreFeatures(primaryVec) && vectors.hasGenreFeatures(featCentroid)) {
        artistVec = vectors.blendVectors([
          { vec: primaryVec, weight: 0.7 },
          { vec: featCentroid, weight: 0.3 },
        ]);
      } else if (!vectors.hasGenreFeatures(primaryVec) && vectors.hasGenreFeatures(featCentroid)) {
        artistVec = featCentroid;
      }
    }

    const recMeta = p.recordingMbid ? recordingMetaByMbid[String(p.recordingMbid).toLowerCase()] : null;
    const rgMbid = p.releaseGroupMbid
      ? String(p.releaseGroupMbid).toLowerCase()
      : (recMeta && recMeta.releaseGroupMbid ? String(recMeta.releaseGroupMbid).toLowerCase() : null);
    const rgMeta = (rgMbid && rgMetaByMbid[rgMbid]) || (p.albumKey && albumMetaByKey[p.albumKey]) || null;

    const trackReleaseYear =
      extractValidReleaseYear(p.releaseYear) ||
      (recMeta ? extractValidReleaseYear(recMeta.releaseYear) : null) ||
      (rgMeta ? extractValidReleaseYear(rgMeta.releaseYear || rgMeta.firstReleaseDate) : null);

    const scriptText = ((p.title || '') + ' ' + (p.artistName || '')).trim() || null;

    // Recording-level vector (if recording has own tags)
    let recVec = {};
    if (recMeta && Array.isArray(recMeta.recordingTags) && recMeta.recordingTags.length > 0) {
      const splitRec = splitTypedTags(recMeta.recordingTags);
      const recDoc = vectors.buildEntityFeatureDoc({
        genres: splitRec.genres,
        tags: splitRec.tags,
        releaseYear: trackReleaseYear,
        bpm: p.bpm,
        gain: p.gain,
        textForScript: scriptText,
      });
      recVec = vectorizeDocWithIdf(recDoc, globalIdf, idfDocCount);
    }

    // Release-group / album-level vector (if album/RG has own tags/genres)
    let rgVec = {};
    if (rgMeta && hasAnyDirectTags(rgMeta)) {
      const rgDoc = vectors.buildEntityFeatureDoc({
        genres: rgMeta.genres,
        tags: rgMeta.tags,
        deezerGenres: rgMeta.deezerGenres,
        releaseYear: trackReleaseYear || extractValidReleaseYear(rgMeta.releaseYear || rgMeta.firstReleaseDate),
        bpm: p.bpm,
        gain: p.gain,
        textForScript: scriptText,
      });
      rgVec = vectorizeDocWithIdf(rgDoc, globalIdf, idfDocCount);
    }

    const hasRec = vectors.hasGenreFeatures(recVec);
    const hasRg = vectors.hasGenreFeatures(rgVec);
    const hasArt = vectors.hasGenreFeatures(artistVec);

    if (hasRec && hasRg && hasArt) {
      return vectors.blendVectors([
        { vec: recVec, weight: 0.5 },
        { vec: rgVec, weight: 0.3 },
        { vec: artistVec, weight: 0.2 },
      ]);
    }
    if (hasRec && hasArt) {
      return vectors.blendVectors([
        { vec: recVec, weight: 0.65 },
        { vec: artistVec, weight: 0.35 },
      ]);
    }
    if (hasRec && hasRg) {
      return vectors.blendVectors([
        { vec: recVec, weight: 0.6 },
        { vec: rgVec, weight: 0.4 },
      ]);
    }
    if (hasRec) {
      return recVec;
    }
    if (hasRg && hasArt) {
      return vectors.blendVectors([
        { vec: rgVec, weight: 0.55 },
        { vec: artistVec, weight: 0.45 },
      ]);
    }
    if (hasRg) {
      return rgVec;
    }
    if (hasArt) {
      // If track has explicit releaseYear or audio features (bpm/gain), reflect them cleanly
      const aMeta = p.artistKey ? artistMetaByKey[p.artistKey] : null;
      if (aMeta && hasAnyDirectTags(aMeta) && (trackReleaseYear !== null || Number.isFinite(p.bpm) || Number.isFinite(p.gain))) {
        const trackArtDoc = vectors.buildEntityFeatureDoc({
          genres: aMeta.genres,
          tags: aMeta.tags,
          deezerGenres: aMeta.deezerGenres,
          releaseYear: trackReleaseYear || computeMedianYear(getArtistHonestReleaseYears(p.artistKey)),
          area: aMeta.area || null,
          bpm: p.bpm,
          gain: p.gain,
          textForScript: scriptText,
        });
        const rebuilt = vectorizeDocWithIdf(trackArtDoc, globalIdf, idfDocCount);
        if (vectors.hasGenreFeatures(rebuilt)) {
          if (featVecs.length > 0) {
            return vectors.blendVectors([
              { vec: rebuilt, weight: 0.7 },
              { vec: vectors.centroid(featVecs), weight: 0.3 },
            ]);
          }
          return rebuilt;
        }
      }
      return artistVec;
    }
    return {};
  }

  function buildAlbumVector(albKey, artistKey, rgMbid, dzGenres, releaseYear, title) {
    const artistVec = getArtistVector(artistKey);
    const rgMeta = (rgMbid && rgMetaByMbid[String(rgMbid).toLowerCase()]) || (albKey && albumMetaByKey[albKey]) || null;
    const mergedDzGenres = [];
    if (rgMeta && Array.isArray(rgMeta.deezerGenres)) {
      for (let i = 0; i < rgMeta.deezerGenres.length; i += 1) {
        mergedDzGenres.push(rgMeta.deezerGenres[i]);
      }
    }
    if (Array.isArray(dzGenres)) {
      for (let i = 0; i < dzGenres.length; i += 1) {
        if (mergedDzGenres.indexOf(dzGenres[i]) === -1) {
          mergedDzGenres.push(dzGenres[i]);
        }
      }
    }

    let rgVec = {};
    if ((rgMeta && hasAnyDirectTags(rgMeta)) || mergedDzGenres.length > 0) {
      const rgDoc = vectors.buildEntityFeatureDoc({
        genres: rgMeta ? rgMeta.genres : [],
        tags: rgMeta ? rgMeta.tags : [],
        deezerGenres: mergedDzGenres,
        releaseYear: extractValidReleaseYear(releaseYear) || (rgMeta ? extractValidReleaseYear(rgMeta.releaseYear || rgMeta.firstReleaseDate) : null),
        textForScript: title || null,
      });
      rgVec = vectorizeDocWithIdf(rgDoc, globalIdf, idfDocCount);
    }

    if (vectors.hasGenreFeatures(rgVec) && vectors.hasGenreFeatures(artistVec)) {
      return vectors.blendVectors([
        { vec: rgVec, weight: 0.55 },
        { vec: artistVec, weight: 0.45 },
      ]);
    }
    if (vectors.hasGenreFeatures(rgVec)) {
      return rgVec;
    }
    return artistVec;
  }

  // Precompute album vectors for user albums so albumPpmi can also be content-gated
  const albumEntityVectors = Object.create(null);
  for (let i = 0; i < rankedUserAlbums.length; i += 1) {
    const alb = rankedUserAlbums[i];
    const v = buildAlbumVector(alb.key, alb.artistKey, alb.releaseGroupMbid, null, null, alb.title);
    if (vectors.hasGenreFeatures(v)) {
      albumEntityVectors[alb.key] = v;
    }
  }

  // 7. Content-Gated Sliding-Window SPPMI Matrices (prevents cross-genre eclectic session leakage)
  const artistPpmi = sessions.buildPpmiMatrix(userSessions, keys.resolveArtistKey, {
    minCount: 2,
    maxNeighbors: 25,
    windowSize: 3,
    distanceDecay: true,
    shift: 0.5,
    entityVectors: entityVectors,
    minContentSimilarity: 0.15,
  });
  const albumPpmi = sessions.buildPpmiMatrix(userSessions, keys.resolveAlbumKey, {
    minCount: 2,
    maxNeighbors: 20,
    windowSize: 3,
    distanceDecay: true,
    shift: 0.5,
    entityVectors: albumEntityVectors,
    minContentSimilarity: 0.15,
  });

  // Overall user taste centroid (ONLY for empty circadian-slot fallback — NEVER for candidates!)
  const allUserVecs = [];
  const allUserWeights = [];
  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    const v = entityVectors[rankedUserArtists[i].key];
    if (vectors.hasGenreFeatures(v)) {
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
  for (let i = 0; i < sessions.TIME_SLOTS.length; i += 1) {
    const slot = sessions.TIME_SLOTS[i];
    if (!circadianProfile[slot] || !vectors.hasGenreFeatures(circadianProfile[slot])) {
      circadianProfile[slot] = globalUserCentroid;
    }
  }

  // 9. Adaptive Outlier-Rejecting Spherical K-Means Clustering & Honest Era Naming
  const clusterItems = [];
  for (let i = 0; i < rankedUserArtists.length; i += 1) {
    const a = rankedUserArtists[i];
    const vec = entityVectors[a.key];
    if (vectors.hasGenreFeatures(vec)) {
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
    restarts: 5,
    compressWeights: true,
    minAssignSimilarity: MIN_CLUSTER_GENRE_SIMILARITY,
    adaptive: true,
    useGenreSimilarity: true,
  });
  const namedClusters = kmeans.nameClusters(kmResult.clusters, entityTagsForNaming, globalTagDf, {
    topTagCount: 4,
    entityYears: entityYearsForNaming,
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
      centroid: c.centroid || {},
      itemIds: c.itemIds || [],
      inlierIds: c.inlierIds || c.itemIds || [],
      size: c.size || 0,
      totalWeight: c.totalWeight || 0,
      coherence: c.coherence || 0,
    };
  });

  // 10. Build Candidate Pools (Tracks & Albums) with Per-Cluster Expansion & Genre-Verified Discovery
  const trackCandidateMap = Object.create(null); // sig -> candidate
  const albumCandidateMap = Object.create(null); // sig -> candidate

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
      existing.releaseYear = existing.releaseYear || cand.releaseYear || null;
      existing.preview_url = cand.preview_url || existing.preview_url;
    }
    if (!vectors.hasGenreFeatures(existing.vector) && vectors.hasGenreFeatures(cand.vector)) {
      existing.vector = cand.vector;
    }
    if (!existing.releaseYear && cand.releaseYear) {
      existing.releaseYear = cand.releaseYear;
    }
    if (!existing.release_date && cand.release_date) {
      existing.release_date = cand.release_date;
    }
    existing.cfScore = Math.max(existing.cfScore || 0, cand.cfScore || 0);
    if (cand.isDiscovery === false) {
      existing.isDiscovery = false;
    }
  }

  // 10a. User history tracks (familiar anchor tracks with track-level vectors & actual release years)
  const maxHistoryTracks = Math.min(sortedHistoryTracks.length, 160);
  for (let i = 0; i < maxHistoryTracks; i += 1) {
    const t = sortedHistoryTracks[i];
    const recMeta = t.recordingMbid ? recordingMetaByMbid[String(t.recordingMbid).toLowerCase()] : null;
    const rgMbid = t.releaseGroupMbid || (recMeta && recMeta.releaseGroupMbid) || null;
    const rgMeta = (rgMbid && rgMetaByMbid[String(rgMbid).toLowerCase()]) || (t.albumKey && albumMetaByKey[t.albumKey]) || null;
    const relYear =
      (recMeta ? extractValidReleaseYear(recMeta.releaseYear) : null) ||
      (rgMeta ? extractValidReleaseYear(rgMeta.releaseYear || rgMeta.firstReleaseDate) : null);
    const relDate = (rgMeta && rgMeta.firstReleaseDate) || (relYear ? String(relYear) : '');
    const caaCover = rgMbid ? musicbrainz.getCoverArtUrl(rgMbid, 500) : '';

    const trackVec = buildTrackVector({
      recordingMbid: t.recordingMbid,
      releaseGroupMbid: rgMbid,
      albumKey: t.albumKey,
      artistKey: t.artistKey,
      artistMbids: t.artistMbids,
      artistCredits: t.artistCredits,
      releaseYear: relYear,
      title: t.trackName,
      artistName: t.artistName,
    });

    addTrackCandidate({
      id: makeTrackId({ recordingMbid: t.recordingMbid, artists: t.artistName, name: t.trackName }),
      trackKey: t.key,
      artistKey: t.artistKey,
      albumKey: t.albumKey,
      name: t.trackName,
      artists: t.artistName,
      album_name: t.albumName || (recMeta && recMeta.releaseName) || '',
      cover_url: caaCover || '',
      duration_ms: t.durationMs || (recMeta && recMeta.lengthMs) || 0,
      isrc: t.isrc || '',
      release_date: relDate,
      releaseYear: relYear,
      recordingMbid: t.recordingMbid,
      releaseGroupMbid: rgMbid,
      vector: trackVec,
      cfScore: Math.min(0.35, 0.12 + 0.08 * Math.log1p(t.decayedWeight)),
      playCount: t.playCount,
      isDiscovery: false,
      isNovel: false,
    });
  }

  // 10b. ListenBrainz Collaborative Filtering recommendations (enriched via LB bulk recording metadata!)
  let cfMbResolved = 0;
  for (let i = 0; i < cfRecs.length; i += 1) {
    const rec = cfRecs[i];
    const recMeta = rec.recordingMbid ? recordingMetaByMbid[String(rec.recordingMbid).toLowerCase()] : null;

    let trackName = cleanString(rec.trackName || (recMeta && recMeta.name) || '');
    let artistName = cleanString(
      rec.artistName ||
        (recMeta && Array.isArray(recMeta.artists) && recMeta.artists.length > 0 ? recMeta.artists[0].name : '')
    );
    let releaseName = cleanString(rec.releaseName || (recMeta && recMeta.releaseName) || '');
    let releaseGroupMbid = rec.releaseGroupMbid || (recMeta && recMeta.releaseGroupMbid) || null;
    let isrc = '';
    let durationMs = (recMeta && recMeta.lengthMs) || 0;
    let relYear = recMeta ? extractValidReleaseYear(recMeta.releaseYear) : null;
    let coverUrl = releaseGroupMbid ? musicbrainz.getCoverArtUrl(releaseGroupMbid, 500) : '';
    let recArtistMbids = Array.isArray(rec.artistMbids) && rec.artistMbids.length > 0 ? rec.artistMbids.slice() : [];
    if (recArtistMbids.length === 0 && recMeta && Array.isArray(recMeta.artists)) {
      for (let raIdx = 0; raIdx < recMeta.artists.length; raIdx += 1) {
        if (recMeta.artists[raIdx] && recMeta.artists[raIdx].mbid) {
          recArtistMbids.push(recMeta.artists[raIdx].mbid);
        }
      }
    }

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
        durationMs = mbRec.lengthMs || durationMs;
        relYear = relYear || extractValidReleaseYear(mbRec.firstReleaseDate || mbRec.year);
        coverUrl = mbRec.coverArtUrl || coverUrl || '';
        if (recArtistMbids.length === 0 && Array.isArray(mbRec.artistMbids)) {
          recArtistMbids = mbRec.artistMbids.slice();
        }
      }
    }

    if (!trackName || !artistName) {
      continue;
    }

    const primaryMbid = recArtistMbids.length > 0 ? recArtistMbids[0] : null;
    const artistKey = keys.registerArtist(artistName, primaryMbid);
    const albumKey = releaseName ? keys.registerAlbum(releaseName, artistKey, releaseGroupMbid) : null;
    const sig = buildTrackSignature(artistName, trackName);
    const isDisc = !knownTrackSigs.has(sig);

    const trackVec = buildTrackVector({
      recordingMbid: rec.recordingMbid,
      releaseGroupMbid: releaseGroupMbid,
      albumKey: albumKey,
      artistKey: artistKey,
      artistMbids: recArtistMbids,
      releaseYear: relYear,
      title: trackName,
      artistName: artistName,
    });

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
      release_date: relYear ? String(relYear) : '',
      releaseYear: relYear,
      recordingMbid: rec.recordingMbid || null,
      releaseGroupMbid: releaseGroupMbid,
      vector: trackVec,
      cfScore: clamp(Number(rec.score) || 0.6, 0.1, 1),
      playCount: isDisc ? 0 : 1,
      isDiscovery: isDisc,
      isNovel: isDisc,
    });
  }

  // 10c. Per-Cluster Inlier Expansion (top 3 inlier artists per cluster via Deezer, passing deezerArtistId)
  const expandedInlierArtists = new Set();
  const expandedInlierAlbums = new Set();

  for (let cIdx = 0; cIdx < clusters.length; cIdx += 1) {
    const cl = clusters[cIdx];
    const inliers = (cl.inlierIds || cl.itemIds || []).slice().sort(function (ka, kb) {
      const wa = artistStats[ka] ? artistStats[ka].decayedWeight : 0;
      const wb = artistStats[kb] ? artistStats[kb].decayedWeight : 0;
      return wb - wa;
    });

    const topInliers = inliers.slice(0, 3);
    for (let i = 0; i < topInliers.length; i += 1) {
      const aKey = topInliers[i];
      if (expandedInlierArtists.has(aKey)) {
        continue;
      }
      expandedInlierArtists.add(aKey);
      const aStat = artistStats[aKey];
      const aName = (aStat && aStat.name) || keys.artistKeyToName[aKey];
      if (!aName) {
        continue;
      }
      const aMeta = artistMetaByKey[aKey];
      const dzArtistId = aMeta && aMeta.deezerArtistId ? aMeta.deezerArtistId : undefined;

      const dzTracks = deezer.getArtistTopTracks(ctx, aName, 5, {
        resolveIsrcs: false,
        artistId: dzArtistId,
      });
      for (let t = 0; t < dzTracks.length; t += 1) {
        const dzTrk = dzTracks[t];
        if (aMeta && !aMeta.deezerArtistId && dzTrk.artistId) {
          aMeta.deezerArtistId = String(dzTrk.artistId);
        }
        const sig = buildTrackSignature(dzTrk.artistName || aName, dzTrk.title);
        const isDisc = !knownTrackSigs.has(sig);
        const albKey = dzTrk.albumTitle ? keys.registerAlbum(dzTrk.albumTitle, aKey, null) : null;
        const trkYear = extractValidReleaseYear(dzTrk.year || dzTrk.releaseDate);
        if (trkYear !== null) {
          recordArtistReleaseYear(aKey, trkYear);
        }
        const trkVec = buildTrackVector({
          albumKey: albKey,
          artistKey: aKey,
          releaseYear: trkYear,
          bpm: dzTrk.bpm,
          gain: dzTrk.gain,
          title: dzTrk.title,
          artistName: dzTrk.artistName || aName,
        });
        addTrackCandidate({
          id: 'track:dz:' + dzTrk.deezerId,
          deezer_id: dzTrk.deezerId,
          trackKey: 'track:dz:' + dzTrk.deezerId,
          artistKey: aKey,
          albumKey: albKey,
          name: dzTrk.title,
          artists: dzTrk.artists || dzTrk.artistName || aName,
          album_name: dzTrk.albumTitle || '',
          album_id: dzTrk.albumId ? 'album:dz:' + dzTrk.albumId : '',
          artist_id: dzTrk.artistId || '',
          duration_ms: dzTrk.durationMs || 0,
          cover_url: dzTrk.coverUrl || '',
          isrc: dzTrk.isrc || '',
          release_date: dzTrk.releaseDate || (trkYear ? String(trkYear) : ''),
          releaseYear: trkYear,
          preview_url: dzTrk.previewUrl || '',
          explicit: Boolean(dzTrk.explicit),
          vector: trkVec,
          cfScore: isDisc ? 0.45 : 0.25,
          playCount: isDisc ? 0 : 2,
          isDiscovery: isDisc,
          isNovel: isDisc,
        });
      }

      // Expand Deezer albums for top 2 inliers per cluster
      if (i < 2 && !expandedInlierAlbums.has(aKey)) {
        expandedInlierAlbums.add(aKey);
        const dzAlbums = deezer.getArtistAlbums(ctx, aName, 3, {
          recordType: 'album',
          artistId: (aMeta && aMeta.deezerArtistId) || dzArtistId,
        });
        for (let aIdx = 0; aIdx < dzAlbums.length; aIdx += 1) {
          const dzAlb = dzAlbums[aIdx];
          const albSig = buildAlbumSignature(dzAlb.artistName || aName, dzAlb.title);
          if (!albSig || albumCandidateMap[albSig]) {
            continue;
          }
          const albKey = keys.registerAlbum(dzAlb.title, aKey, null);
          const knownPlays = albumPlayStats[albKey] ? albumPlayStats[albKey].playCount : 0;
          const albYear = extractValidReleaseYear(dzAlb.year || dzAlb.releaseDate);
          const albGenres = extractDeezerAlbumGenres(dzAlb);
          const albVec = buildAlbumVector(albKey, aKey, null, albGenres, albYear, dzAlb.title);
          albumCandidateMap[albSig] = {
            id: 'album:dz:' + dzAlb.deezerId,
            deezer_id: dzAlb.deezerId,
            albumKey: albKey,
            artistKey: aKey,
            name: dzAlb.title,
            artists: dzAlb.artistName || aName,
            artist_id: dzAlb.artistId || '',
            cover_url: dzAlb.coverUrl || '',
            release_date: dzAlb.releaseDate || (albYear ? String(albYear) : ''),
            total_tracks: dzAlb.trackCount || 0,
            album_type: dzAlb.recordType || 'album',
            vector: albVec,
            cfScore: knownPlays === 0 ? 0.55 : 0.3,
            playCount: knownPlays,
            isNovel: knownPlays === 0,
            novelty: knownPlays === 0 ? 0.72 : Math.exp(-0.35 * knownPlays),
          };
        }
      }
    }
  }

  // 10d. Per-Cluster Discovery Artists (LB Labs Similar Artists + Deezer Related) with VERIFIED OWN GENRES
  // NEVER blindly copy seed tags onto similar artists!
  const discoveryByKey = Object.create(null); // artistKey -> { key, name, mbid, deezerArtistId, score, targetClusters: Set }
  const discoveryKeysOrder = [];

  function registerDiscoveryCandidate(name, mbid, dzId, score, clusterIdx) {
    const cleanName = cleanString(name || '');
    if (!cleanName) {
      return;
    }
    const key = keys.registerArtist(cleanName, mbid);
    if (!key) {
      return;
    }
    trackArtistMbid(key, mbid);
    if (!discoveryByKey[key]) {
      discoveryByKey[key] = {
        key: key,
        name: cleanName,
        mbid: isUuid(mbid) ? mbid.toLowerCase() : (keys.artistKeyToMbid[key] || null),
        deezerArtistId: dzId ? String(dzId) : null,
        score: clamp(Number(score) || 0.65, 0.25, 1),
        targetClusters: new Set([clusterIdx]),
      };
      discoveryKeysOrder.push(key);
    } else {
      discoveryByKey[key].score = Math.max(discoveryByKey[key].score, clamp(Number(score) || 0.65, 0.25, 1));
      discoveryByKey[key].targetClusters.add(clusterIdx);
      if (!discoveryByKey[key].mbid && isUuid(mbid)) {
        discoveryByKey[key].mbid = mbid.toLowerCase();
      }
      if (!discoveryByKey[key].deezerArtistId && dzId) {
        discoveryByKey[key].deezerArtistId = String(dzId);
      }
    }
  }

  const queriedLabsSeeds = new Set();
  const queriedDzRelatedSeeds = new Set();

  for (let cIdx = 0; cIdx < clusters.length; cIdx += 1) {
    const cl = clusters[cIdx];
    const inliers = (cl.inlierIds || cl.itemIds || []).slice().sort(function (ka, kb) {
      const wa = artistStats[ka] ? artistStats[ka].decayedWeight : 0;
      const wb = artistStats[kb] ? artistStats[kb].decayedWeight : 0;
      return wb - wa;
    });

    const clusterSeedMbids = [];
    for (let i = 0; i < inliers.length && clusterSeedMbids.length < 2; i += 1) {
      const aKey = inliers[i];
      const mbid = (artistStats[aKey] && artistStats[aKey].mbid) || keys.artistKeyToMbid[aKey] || '';
      if (isUuid(mbid) && !queriedLabsSeeds.has(mbid.toLowerCase())) {
        queriedLabsSeeds.add(mbid.toLowerCase());
        clusterSeedMbids.push(mbid.toLowerCase());
      }
    }

    // Safe per-seed LB Labs similar artists (batch: false default prevents cross-seed poisoning)
    if (clusterSeedMbids.length > 0) {
      const sims = listenbrainz.fetchSimilarArtists(ctx, clusterSeedMbids, {
        maxSeedArtists: 2,
        limit: 8,
        bypassCache: bypassCache,
      });
      for (let s = 0; s < Math.min(sims.length, 4); s += 1) {
        const sim = sims[s];
        registerDiscoveryCandidate(sim.artistName, sim.artistMbid, null, sim.score, cIdx);
      }
    }

    // Deezer related artists for top 1 inlier seed per cluster (strict HTTP budget)
    let dzRelAdded = 0;
    for (let i = 0; i < inliers.length && dzRelAdded < 1; i += 1) {
      const aKey = inliers[i];
      if (queriedDzRelatedSeeds.has(aKey)) {
        continue;
      }
      queriedDzRelatedSeeds.add(aKey);
      const aName = (artistStats[aKey] && artistStats[aKey].name) || keys.artistKeyToName[aKey];
      if (!aName) {
        continue;
      }
      dzRelAdded += 1;
      const aMeta = artistMetaByKey[aKey];
      const rels = deezer.getArtistRelated(ctx, aName, 4, {
        artistId: aMeta && aMeta.deezerArtistId ? aMeta.deezerArtistId : undefined,
      });
      for (let r = 0; r < rels.length; r += 1) {
        const rel = rels[r];
        registerDiscoveryCandidate(rel.name, null, rel.deezerId || rel.artistId, rel.score || 0.7, cIdx);
      }
    }
  }

  // Verify discovery artists' OWN metadata via LB artist bulk -> bounded Deezer albums+genreMap -> remaining MB budget
  const discMbidsToVerify = [];
  const seenDiscMbids = new Set();
  for (let i = 0; i < discoveryKeysOrder.length; i += 1) {
    const d = discoveryByKey[discoveryKeysOrder[i]];
    if (d.mbid && !hasAnyDirectTags(artistMetaByKey[d.key]) && !seenDiscMbids.has(d.mbid)) {
      seenDiscMbids.add(d.mbid);
      discMbidsToVerify.push(d.mbid);
    }
  }
  if (discMbidsToVerify.length > 0) {
    const discBulkMap = listenbrainz.fetchArtistMetadataBulk(ctx, discMbidsToVerify, {
      bypassCache: bypassCache,
    });
    const dbKeys = Object.keys(discBulkMap);
    for (let i = 0; i < dbKeys.length; i += 1) {
      applyLbBulkArtistMeta(discBulkMap[dbKeys[i]], null);
    }
  }

  // Cap discovery artists processed & Deezer expansion calls to stay well within Mornye QuickJS timeout
  const MAX_DISCOVERY_VERIFY = 12;
  const MAX_DISCOVERY_EXPAND = 8;
  const MAX_DISCOVERY_ALBUM_VERIFY = 6;
  const MAX_DISCOVERY_ALBUMS_SHELF = 6;
  const verifiedDiscoveryKeys = [];
  const discoveryPrefetchedAlbums = Object.create(null);
  let discAlbumVerifyCount = 0;

  for (
    let i = 0;
    i < Math.min(discoveryKeysOrder.length, MAX_DISCOVERY_VERIFY) &&
    verifiedDiscoveryKeys.length < MAX_DISCOVERY_EXPAND;
    i += 1
  ) {
    const dKey = discoveryKeysOrder[i];
    const disc = discoveryByKey[dKey];
    let dMeta = artistMetaByKey[dKey];
    if (dMeta && !dMeta.deezerArtistId && disc.deezerArtistId) {
      dMeta.deezerArtistId = disc.deezerArtistId;
    }

    // Fallback 1: Bounded Deezer albums + genreMap for discovery artists without LB bulk tags
    if (!hasAnyDirectTags(dMeta) && discAlbumVerifyCount < MAX_DISCOVERY_ALBUM_VERIFY) {
      discAlbumVerifyCount += 1;
      const dzAlbs = enrichArtistFromDeezerAlbums(
        dKey,
        disc.name,
        disc.deezerArtistId || (dMeta && dMeta.deezerArtistId) || null,
        false
      );
      if (Array.isArray(dzAlbs) && dzAlbs.length > 0) {
        discoveryPrefetchedAlbums[dKey] = dzAlbs;
      }
      dMeta = artistMetaByKey[dKey];
    }

    // Fallback 2: Remaining MB budget if still lacking tags and has MBID
    if (!hasAnyDirectTags(dMeta) && disc.mbid && mbBudget.used < mbBudget.maxRequests) {
      const mbMeta = musicbrainz.getArtistMetadata(
        ctx,
        { mbid: disc.mbid, name: disc.name },
        { budget: mbBudget }
      );
      if (mbMeta) {
        dMeta = ensureArtistMeta(dKey, disc.mbid);
        if (Array.isArray(mbMeta.genres) && mbMeta.genres.length > 0) {
          mergeTagListIntoMeta(dMeta.genres, mbMeta.genres);
        }
        const uTags = Array.isArray(mbMeta.userTags)
          ? mbMeta.userTags
          : (Array.isArray(mbMeta.tags) ? mbMeta.tags : []);
        if (uTags.length > 0) {
          mergeTagListIntoMeta(dMeta.tags, uTags);
        }
        if (!dMeta.area && (mbMeta.area || mbMeta.country)) {
          dMeta.area = mbMeta.area || mbMeta.country;
        }
        if (!dMeta.type && mbMeta.type) {
          dMeta.type = mbMeta.type;
        }
        if (!dMeta.beginYear && mbMeta.beginYear) {
          dMeta.beginYear = extractValidReleaseYear(mbMeta.beginYear);
        }
      }
    }

    // Build verified vector from discovery artist's OWN metadata (NEVER fabricate seed tags!)
    let dVec = getArtistVector(dKey);
    if (!vectors.hasGenreFeatures(dVec) && hasAnyDirectTags(dMeta)) {
      const rawDoc = buildArtistRawDoc(dKey);
      dVec = vectorizeDocWithIdf(rawDoc, globalIdf, idfDocCount);
      if (vectors.hasGenreFeatures(dVec)) {
        entityVectors[dKey] = dVec;
        const canonNames = extractCanonicalTagNames(dMeta);
        if (canonNames.length > 0) {
          const nm = {};
          for (let t = 0; t < canonNames.length; t += 1) {
            nm[canonNames[t]] = (nm[canonNames[t]] || 0) + 1;
          }
          entityTagsForNaming[dKey] = nm;
        }
      }
    }

    if (!vectors.hasGenreFeatures(dVec)) {
      continue;
    }

    // Gate: accept discovery artist ONLY if its OWN verified genreSimilarity >= 0.30 to at least one target cluster
    let matchesTargetCluster = false;
    disc.targetClusters.forEach(function (cIdx) {
      if (clusters[cIdx] && vectors.genreSimilarity(dVec, clusters[cIdx].centroid) >= MIN_CLUSTER_GENRE_SIMILARITY) {
        matchesTargetCluster = true;
      }
    });
    if (!matchesTargetCluster) {
      continue;
    }

    verifiedDiscoveryKeys.push(dKey);
    const effectiveDzId = (dMeta && dMeta.deezerArtistId) || disc.deezerArtistId || undefined;

    const topTracks = deezer.getArtistTopTracks(ctx, disc.name, 4, {
      resolveIsrcs: false,
      artistId: effectiveDzId,
    });
    for (let t = 0; t < topTracks.length; t += 1) {
      const dzTrk = topTracks[t];
      const rankFactor = 1 - t * 0.08;
      const sig = buildTrackSignature(dzTrk.artistName || disc.name, dzTrk.title);
      const isDisc = !knownTrackSigs.has(sig);
      const albKey = dzTrk.albumTitle ? keys.registerAlbum(dzTrk.albumTitle, dKey, null) : null;
      const trkYear = extractValidReleaseYear(dzTrk.year || dzTrk.releaseDate);
      const trkVec = buildTrackVector({
        albumKey: albKey,
        artistKey: dKey,
        releaseYear: trkYear,
        bpm: dzTrk.bpm,
        gain: dzTrk.gain,
        title: dzTrk.title,
        artistName: dzTrk.artistName || disc.name,
      });

      addTrackCandidate({
        id: 'track:dz:' + dzTrk.deezerId,
        deezer_id: dzTrk.deezerId,
        trackKey: 'track:dz:' + dzTrk.deezerId,
        artistKey: dKey,
        albumKey: albKey,
        name: dzTrk.title,
        artists: dzTrk.artists || dzTrk.artistName || disc.name,
        album_name: dzTrk.albumTitle || '',
        album_id: dzTrk.albumId ? 'album:dz:' + dzTrk.albumId : '',
        artist_id: dzTrk.artistId || '',
        duration_ms: dzTrk.durationMs || 0,
        cover_url: dzTrk.coverUrl || '',
        isrc: dzTrk.isrc || '',
        release_date: dzTrk.releaseDate || (trkYear ? String(trkYear) : ''),
        releaseYear: trkYear,
        preview_url: dzTrk.previewUrl || '',
        explicit: Boolean(dzTrk.explicit),
        vector: trkVec,
        cfScore: clamp(disc.score * rankFactor, 0.2, 1),
        playCount: isDisc ? 0 : 1,
        isDiscovery: isDisc,
        isNovel: isDisc,
      });
    }

    // Albums from verified discovery artists for weekly & deep discovery shelves (bounded)
    if (verifiedDiscoveryKeys.length <= MAX_DISCOVERY_ALBUMS_SHELF) {
      const dzAlbums =
        discoveryPrefetchedAlbums[dKey] ||
        deezer.getArtistAlbums(ctx, disc.name, 3, {
          recordType: 'album',
          artistId: effectiveDzId,
        });
      for (let aIdx = 0; aIdx < Math.min(dzAlbums.length, 3); aIdx += 1) {
        const dzAlb = dzAlbums[aIdx];
        const albSig = buildAlbumSignature(dzAlb.artistName || disc.name, dzAlb.title);
        if (!albSig || albumCandidateMap[albSig]) {
          continue;
        }
        const albKey = keys.registerAlbum(dzAlb.title, dKey, null);
        const knownPlays = albumPlayStats[albKey] ? albumPlayStats[albKey].playCount : 0;
        const isNovelAlb = knownPlays === 0 && !knownArtistKeys.has(dKey);
        const albYear = extractValidReleaseYear(dzAlb.year || dzAlb.releaseDate);
        const albGenres = extractDeezerAlbumGenres(dzAlb);
        const albVec = buildAlbumVector(albKey, dKey, null, albGenres, albYear, dzAlb.title);
        albumCandidateMap[albSig] = {
          id: 'album:dz:' + dzAlb.deezerId,
          deezer_id: dzAlb.deezerId,
          albumKey: albKey,
          artistKey: dKey,
          name: dzAlb.title,
          artists: dzAlb.artistName || disc.name,
          artist_id: dzAlb.artistId || '',
          cover_url: dzAlb.coverUrl || '',
          release_date: dzAlb.releaseDate || (albYear ? String(albYear) : ''),
          total_tracks: dzAlb.trackCount || 0,
          album_type: dzAlb.recordType || 'album',
          vector: albVec,
          cfScore: clamp(disc.score * (1 - aIdx * 0.1), 0.3, 1),
          playCount: knownPlays,
          isNovel: isNovelAlb,
          novelty: knownPlays === 0 ? (knownArtistKeys.has(dKey) ? 0.78 : 1.0) : Math.exp(-0.35 * knownPlays),
        };
      }
    }
  }

  // 10e. Add user albums (from listens & top release-groups) into albumCandidateMap
  for (let i = 0; i < Math.min(rankedUserAlbums.length, 40); i += 1) {
    const alb = rankedUserAlbums[i];
    const albSig = buildAlbumSignature(alb.artistName, alb.title);
    if (!albSig) {
      continue;
    }
    const rgMeta = (alb.releaseGroupMbid && rgMetaByMbid[alb.releaseGroupMbid.toLowerCase()]) || albumMetaByKey[alb.key] || null;
    const albYear = rgMeta ? extractValidReleaseYear(rgMeta.releaseYear || rgMeta.firstReleaseDate) : null;
    const albVec = albumEntityVectors[alb.key] || buildAlbumVector(alb.key, alb.artistKey, alb.releaseGroupMbid, null, albYear, alb.title);
    const existing = albumCandidateMap[albSig];
    const decayBoost = clamp(Math.log1p(alb.recentWeight || alb.decayedWeight) / 3, 0, 1);
    if (existing) {
      existing.albumKey = alb.key;
      existing.releaseGroupMbid = alb.releaseGroupMbid || existing.releaseGroupMbid;
      existing.playCount = Math.max(existing.playCount || 0, alb.playCount || 0);
      existing.cfScore = Math.max(existing.cfScore || 0, 0.25 + 0.35 * decayBoost);
      if (!vectors.hasGenreFeatures(existing.vector) && vectors.hasGenreFeatures(albVec)) {
        existing.vector = albVec;
      }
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
        release_date: (rgMeta && rgMeta.firstReleaseDate) || (albYear ? String(albYear) : ''),
        total_tracks: 0,
        album_type: 'album',
        vector: albVec,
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

  // 11. Generate Pure Coherent Cluster Mixes (Gated Scoring -> Coherence MMR -> Sequencing -> Honest Track-Verified Naming)
  const dzTrackLookupBudget = { used: 0 };
  const MAX_TRAIN_TRACK_LOOKUPS = 6;
  const rawClusterMixEntries = [];

  // Identify primary genres that have an older-decade cluster (to decide whether "2020s" contrast is warranted)
  const olderPrimaryGenres = new Set();
  for (let cIdx = 0; cIdx < clusters.length; cIdx += 1) {
    const cl = clusters[cIdx];
    const dec = cl.decade;
    if (dec && dec !== '2020s' && Array.isArray(cl.topTags) && cl.topTags.length > 0) {
      olderPrimaryGenres.add(cl.topTags[0]);
    }
  }

  for (let cIdx = 0; cIdx < clusters.length; cIdx += 1) {
    const cluster = clusters[cIdx];
    if (!vectors.hasGenreFeatures(cluster.centroid)) {
      continue;
    }
    const seedKeys = (cluster.inlierIds || cluster.itemIds || []).slice(0, 10);

    const scored = scorer.scoreCandidatesForCluster(allTrackCandidates, cluster.centroid, {
      explorationWeight: settings.exploration_weight,
      minContentSimilarity: MIN_CLUSTER_GENRE_SIMILARITY,
      useCircadian: false,
      ppmiMatrix: artistPpmi,
      seedKeys: seedKeys,
      fatigueScores: fatigueScores,
    });

    if (scored.length === 0) {
      continue;
    }

    let reranked = mmr.mmrRerank(scored, {
      explorationWeight: settings.exploration_weight,
      limit: TRACKS_PER_MIX,
      maxPerArtist: 2,
      dedupeId: true,
      anchorVector: cluster.centroid,
      minAnchorSimilarity: MIN_CLUSTER_GENRE_SIMILARITY,
    });

    // ZERO off-genre backfill: relax maxPerArtist 2 -> 3 strictly within verified cluster candidates
    if (reranked.length < TRACKS_PER_MIX && scored.length > reranked.length) {
      reranked = mmr.mmrRerank(scored, {
        explorationWeight: settings.exploration_weight,
        limit: TRACKS_PER_MIX,
        maxPerArtist: 3,
        dedupeId: true,
        anchorVector: cluster.centroid,
        minAnchorSimilarity: MIN_CLUSTER_GENRE_SIMILARITY,
      });
    }

    if (reranked.length === 0) {
      continue;
    }

    const sequenced = sequencer.sequenceTracks(reranked, { centroid: cluster.centroid });
    rawClusterMixEntries.push({
      cluster: cluster,
      sequenced: sequenced,
    });
  }

  // Drop tiny mixes (< 4 coherent tracks) when other coherent mixes exist
  const strongClusterMixEntries = rawClusterMixEntries.filter(function (entry) {
    return entry.sequenced.length >= MIN_COHERENT_TRACKS_PER_MIX;
  });
  const selectedClusterEntries =
    strongClusterMixEntries.length > 0 ? strongClusterMixEntries : rawClusterMixEntries;

  const usedMixTitles = new Set();
  const clusterMixes = [];
  const survivingClusters = [];

  for (let i = 0; i < selectedClusterEntries.length; i += 1) {
    const entry = selectedClusterEntries[i];
    const cluster = entry.cluster;
    const sequenced = entry.sequenced;

    let discoveryCount = 0;
    for (let t = 0; t < sequenced.length; t += 1) {
      if (sequenced[t].isDiscovery) {
        discoveryCount += 1;
      }
    }
    const discoveryPct =
      sequenced.length > 0 ? Math.round((discoveryCount / sequenced.length) * 100) : 0;

    // Verify/compute final mix title directly from the actual selected tracks & their release years
    const allowCurrentDecade = Boolean(
      Array.isArray(cluster.topTags) &&
        cluster.topTags.length > 0 &&
        olderPrimaryGenres.has(cluster.topTags[0])
    );
    const verifiedTitle = kmeans.nameMixFromTracks(
      sequenced,
      cluster.title,
      usedMixTitles,
      {
        entityTags: entityTagsForNaming,
        allowCurrentDecade: allowCurrentDecade,
        topTagCount: 4,
      }
    );
    const finalTopTags =
      Array.isArray(verifiedTitle.topTags) && verifiedTitle.topTags.length > 0
        ? verifiedTitle.topTags
        : cluster.topTags;

    const mornyeTracks = enrichTrackListWithDeezer(
      ctx,
      sequenced.map(function (t, idx) {
        return toMornyeTrack(t, idx + 1);
      }),
      dzTrackLookupBudget,
      MAX_TRAIN_TRACK_LOOKUPS,
      { fetchIsrc: false }
    );

    const mixIdx = clusterMixes.length;
    const mix = toMornyePlaylist(
      {
        id: 'mix:cluster:' + mixIdx,
        name: verifiedTitle.title,
        description: formatTagsForDescription(finalTopTags, discoveryPct),
      },
      mornyeTracks
    );
    mix.clusterIndex = mixIdx;
    mix.discoveryPct = discoveryPct;
    mix.topTags = finalTopTags;
    clusterMixes.push(mix);

    survivingClusters.push({
      index: mixIdx,
      name: verifiedTitle.name,
      title: verifiedTitle.title,
      topTags: finalTopTags,
      decade: verifiedTitle.decade || null,
      centroid: cluster.centroid,
      size: cluster.size,
      totalWeight: cluster.totalWeight,
      coherence: cluster.coherence,
    });
  }

  // 12. Generate Circadian Mixes for all 4 slots (useCircadian: true, instant slot switching in getHomeFeed)
  const circadianMixes = Object.create(null);
  const topSeedKeys = rankedUserArtists.slice(0, 10).map(function (a) {
    return a.key;
  });

  for (let sIdx = 0; sIdx < sessions.TIME_SLOTS.length; sIdx += 1) {
    const slot = sessions.TIME_SLOTS[sIdx];
    const slotMeta = CIRCADIAN_SLOT_META[slot];
    const slotVec = circadianProfile[slot] || globalUserCentroid;
    const hasSlotGenre = vectors.hasGenreFeatures(slotVec);

    let scored = scorer.scoreCandidatesForCluster(
      allTrackCandidates,
      slotVec,
      {
        explorationWeight: settings.exploration_weight,
        minContentSimilarity: hasSlotGenre ? 0.2 : 0,
        useCircadian: true,
        circadianVector: slotVec,
        ppmiMatrix: artistPpmi,
        seedKeys: topSeedKeys,
        fatigueScores: fatigueScores,
      },
      {
        alpha: 0.44,
        beta: 0.2,
        gamma: 0.24,
        delta: 0.12,
        eta: 0.28,
      }
    );

    // Graceful fallback only if a diluted multi-genre circadian slot yielded < 4 tracks
    if (scored.length < MIN_COHERENT_TRACKS_PER_MIX && hasSlotGenre) {
      scored = scorer.scoreCandidatesForCluster(
        allTrackCandidates,
        slotVec,
        {
          explorationWeight: settings.exploration_weight,
          minContentSimilarity: 0,
          useCircadian: true,
          circadianVector: slotVec,
          ppmiMatrix: artistPpmi,
          seedKeys: topSeedKeys,
          fatigueScores: fatigueScores,
        },
        {
          alpha: 0.44,
          beta: 0.2,
          gamma: 0.24,
          delta: 0.12,
          eta: 0.28,
        }
      );
    }

    const reranked = mmr.mmrRerank(scored, {
      explorationWeight: settings.exploration_weight,
      limit: TRACKS_PER_MIX,
      maxPerArtist: 2,
      dedupeId: true,
      anchorVector: hasSlotGenre && scored.length >= MIN_COHERENT_TRACKS_PER_MIX ? slotVec : null,
      minAnchorSimilarity: 0.2,
    });

    const sequenced = sequencer.sequenceTracks(reranked, {
      centroid: hasSlotGenre ? slotVec : null,
    });
    let discCount = 0;
    for (let i = 0; i < sequenced.length; i += 1) {
      if (sequenced[i].isDiscovery) {
        discCount += 1;
      }
    }
    const discPct = sequenced.length > 0 ? Math.round((discCount / sequenced.length) * 100) : 0;

    const baseTracks = sequenced.map(function (t, i) {
      return toMornyeTrack(t, i + 1);
    });
    const finalTracks =
      slot === currentSlot
        ? enrichTrackListWithDeezer(
            ctx,
            baseTracks,
            dzTrackLookupBudget,
            MAX_TRAIN_TRACK_LOOKUPS + 2,
            { fetchIsrc: false }
          )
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
  const centroids = survivingClusters.map(function (c) {
    return c.centroid;
  });
  const recentAlbumKeys = rankedUserAlbums.slice(0, 10).map(function (a) {
    return a.key;
  });

  const scoredWeekAlbums = scorer.scoreAlbumsForWeek(allAlbumCandidates, {
    centroids: centroids,
    useCircadian: false,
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
    useCircadian: false,
    ppmiMatrix: artistPpmi,
    seedKeys: topSeedKeys,
    fatigueScores: fatigueScores,
    albumAffinity: albumAffinity,
    maxFatigue: scorer.DEFAULT_DEEP_DISCOVERY_MAX_FATIGUE,
  });

  if (scoredDiscoveryAlbums.length === 0 && allAlbumCandidates.length > 0) {
    scoredDiscoveryAlbums = scorer.scoreAlbumsDeepDiscovery(allAlbumCandidates, {
      centroids: centroids,
      useCircadian: false,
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

  // Resolve Deezer album covers/IDs for shelf items (capped budget; getAlbum lazily resolves on open)
  const dzAlbumBudget = { used: 0 };
  const MAX_ALBUM_LOOKUPS = 6;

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

  // 14. Build compact, serializable v2 model state for storage persistence
  const compactVectors = Object.create(null);
  const compactArtistNameToKey = Object.create(null);
  const compactArtistMbidByKey = Object.create(null);
  const compactArtistDeezerIdByKey = Object.create(null);

  const vectorSaveList = rankedUserArtists
    .slice(0, 120)
    .map(function (a) {
      return a.key;
    })
    .concat(verifiedDiscoveryKeys.slice(0, 30));

  const savedVecKeys = new Set();
  for (let i = 0; i < vectorSaveList.length; i += 1) {
    const k = vectorSaveList[i];
    if (!k || savedVecKeys.has(k) || !vectors.hasGenreFeatures(entityVectors[k])) {
      continue;
    }
    savedVecKeys.add(k);
    compactVectors[k] = pruneVector(entityVectors[k], 32);
    const name = keys.artistKeyToName[k];
    if (name) {
      const normName = deezer.normalizeArtist(deezer.extractPrimaryArtist(name) || name);
      if (normName) {
        compactArtistNameToKey[normName] = k;
      }
    }
    if (keys.artistKeyToMbid[k]) {
      compactArtistMbidByKey[k] = keys.artistKeyToMbid[k];
    }
    if (artistMetaByKey[k] && artistMetaByKey[k].deezerArtistId) {
      compactArtistDeezerIdByKey[k] = artistMetaByKey[k].deezerArtistId;
    }
  }

  const compactIdf = Object.create(null);
  const idfTerms = Object.keys(globalIdf);
  for (let i = 0; i < idfTerms.length && i < 250; i += 1) {
    const term = idfTerms[i];
    if (Number.isFinite(globalIdf[term]) && globalIdf[term] > 0) {
      compactIdf[term] = Math.round(globalIdf[term] * 10000) / 10000;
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
      clusterCount: survivingClusters.length,
      mixCount: clusterMixes.length + 1,
      weekAlbumCount: weekAlbums.length,
      discoveryAlbumCount: discoveryAlbums.length,
    },
    clusters: survivingClusters.map(function (c) {
      return {
        index: c.index,
        name: c.name,
        title: c.title,
        topTags: c.topTags,
        decade: c.decade,
        centroid: pruneVector(c.centroid, 40),
        size: c.size,
        totalWeight: Math.round(c.totalWeight * 100) / 100,
      };
    }),
    circadianProfile: {
      morning: pruneVector(circadianProfile.morning, 40),
      afternoon: pruneVector(circadianProfile.afternoon, 40),
      evening: pruneVector(circadianProfile.evening, 40),
      late_night: pruneVector(circadianProfile.late_night, 40),
    },
    idf: compactIdf,
    idfDocCount: idfDocCount,
    entityVectors: compactVectors,
    artistNameToKey: compactArtistNameToKey,
    artistKeyToName: keys.artistKeyToName,
    artistKeyToMbid: compactArtistMbidByKey,
    artistDeezerIdByKey: compactArtistDeezerIdByKey,
    artistPpmi: compactPpmi,
    fatigueScores: {
      tracks: pruneFatigueMap(fatigueScores.tracks),
      trackSigs: pruneFatigueMap(fatigueScores.trackSigs),
      albums: pruneFatigueMap(fatigueScores.albums),
      artists: pruneFatigueMap(fatigueScores.artists),
    },
    circadianMixes: circadianMixes,
    clusterMixes: clusterMixes,
    weekAlbums: weekAlbums,
    discoveryAlbums: discoveryAlbums,
  };

  // Flush batched cache index once at end of training
  if (typeof ctx.flushCacheIndex === 'function') {
    ctx.flushCacheIndex();
  }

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
        if (typeof ctx.flushCacheIndex === 'function') {
          ctx.flushCacheIndex();
        }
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

      let resolvedAlbum = null;

      if (dzAlbumId) {
        const result = deezer.getAlbumTracks(ctx, dzAlbumId, { resolveIsrcs: false });
        if (result && Array.isArray(result.tracks) && result.tracks.length > 0) {
          const albInfo = result.album || dzAlbumMeta || cachedAlbum || {};
          resolvedAlbum = toMornyeAlbum(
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
      if (!resolvedAlbum && cachedAlbum && cachedAlbum.name && cachedAlbum.artists) {
        const fallbackTrack = deezer.searchTrack(
          ctx,
          { title: cachedAlbum.name, artist: cachedAlbum.artists, album: cachedAlbum.name },
          { fetchIsrc: true }
        );
        if (fallbackTrack && fallbackTrack.albumId) {
          const retry = deezer.getAlbumTracks(ctx, fallbackTrack.albumId, { resolveIsrcs: false });
          if (retry && Array.isArray(retry.tracks) && retry.tracks.length > 0) {
            resolvedAlbum = toMornyeAlbum(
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
        if (!resolvedAlbum && fallbackTrack) {
          resolvedAlbum = toMornyeAlbum(cachedAlbum, [fallbackTrack]);
        }
      }

      if (typeof ctx.flushCacheIndex === 'function') {
        ctx.flushCacheIndex();
      }
      return resolvedAlbum;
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

      let resolvedTrack = null;

      if (dzId) {
        const found = deezer.getTrackById(ctx, dzId);
        if (found) {
          resolvedTrack = toMornyeTrack(
            Object.assign({}, found, {
              id: cleanId.indexOf('track:') === 0 ? cleanId : 'track:dz:' + found.deezerId,
              deezer_id: found.deezerId,
            }),
            found.trackNumber || 1
          );
        }
      }

      // Lookup in cached model mixes
      if (!resolvedTrack) {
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
              resolvedTrack = toMornyeTrack(
                Object.assign({}, cachedTrack, resolved, {
                  id: cachedTrack.id,
                  deezer_id: resolved.deezerId,
                }),
                cachedTrack.track_number || 1
              );
            }
          }
          if (!resolvedTrack) {
            resolvedTrack = toMornyeTrack(cachedTrack, cachedTrack.track_number || 1);
          }
        }
      }

      if (typeof ctx.flushCacheIndex === 'function') {
        ctx.flushCacheIndex();
      }
      return resolvedTrack;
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
      const modelIdf = (model && model.idf) || null;
      const modelIdfDocCount = (model && model.idfDocCount) || 1;
      const artistNameToKey = (model && model.artistNameToKey) || {};
      const artistKeyToName = (model && model.artistKeyToName) || {};
      const artistKeyToMbid = (model && model.artistKeyToMbid) || {};
      const artistDeezerIdByKey = (model && model.artistDeezerIdByKey) || {};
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
        const primaryArtist = deezer.extractPrimaryArtist(sArtistFull) || sArtistFull.split(',')[0].trim();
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
          const knownVec = aKey && vectors.hasGenreFeatures(entityVectors[aKey]) ? entityVectors[aKey] : null;
          if (knownVec) {
            seedVecs.push(knownVec);
            seedWeights.push(weight);
          }
        }
      }

      const relMbBudget = musicbrainz.createRequestBudget({
        maxRequests: 4,
        minIntervalMs: 1050,
        maxElapsedMs: 6000,
      });

      let cachedDzGenreMap = null;
      function getLazyDzGenreMap() {
        if (cachedDzGenreMap === null) {
          cachedDzGenreMap = deezer.getGenreMap(ctx);
        }
        return cachedDzGenreMap;
      }

      function vectorizeExternalArtistMeta(meta, nameForScript) {
        if (!meta || typeof meta !== 'object') {
          return {};
        }
        const relYear =
          extractValidReleaseYear(meta.releaseYear) ||
          (typeof meta.type === 'string' && meta.type.toLowerCase() === 'group'
            ? extractValidReleaseYear(meta.beginYear)
            : null);
        const doc = vectors.buildEntityFeatureDoc({
          genres: Array.isArray(meta.genres) ? meta.genres : [],
          tags: Array.isArray(meta.userTags) ? meta.userTags : (Array.isArray(meta.tags) ? meta.tags : []),
          deezerGenres: Array.isArray(meta.deezerGenres) ? meta.deezerGenres : [],
          releaseYear: relYear,
          area: meta.area || meta.country || null,
          textForScript: nameForScript || null,
        });
        return vectorizeDocWithIdf(doc, modelIdf, modelIdfDocCount);
      }

      function verifyArtistGenreViaDeezer(artistName, dzArtistId) {
        const dzAlbs = deezer.getArtistAlbums(ctx, artistName, 3, {
          recordType: 'album',
          artistId: dzArtistId || undefined,
        });
        if (!Array.isArray(dzAlbs) || dzAlbs.length === 0) {
          return {};
        }
        const genreMap = getLazyDzGenreMap();
        const dzGenres = [];
        const years = [];
        for (let i = 0; i < dzAlbs.length; i += 1) {
          const alb = dzAlbs[i];
          const y = extractValidReleaseYear(alb.year || alb.releaseDate);
          if (y !== null) {
            years.push(y);
          }
          if (alb.genreId && genreMap[String(alb.genreId)]) {
            const g = cleanString(genreMap[String(alb.genreId)]);
            if (g && g.toLowerCase() !== 'all' && dzGenres.indexOf(g) === -1) {
              dzGenres.push(g);
            }
          }
          if (Array.isArray(alb.genres)) {
            for (let j = 0; j < alb.genres.length; j += 1) {
              const g = cleanString(alb.genres[j]);
              if (g && g.toLowerCase() !== 'all' && dzGenres.indexOf(g) === -1) {
                dzGenres.push(g);
              }
            }
          }
        }
        if (dzGenres.length === 0) {
          return {};
        }
        return vectorizeExternalArtistMeta(
          { deezerGenres: dzGenres, releaseYear: computeMedianYear(years) },
          artistName
        );
      }

      // Resolve unseen seed artists (not in user's cached model) via MB + LB bulk + Deezer fallback
      const unseenSeedVectors = Object.create(null);
      const verifiedCandidateVectors = Object.create(null);
      const unseenToResolve = [];
      for (let i = 0; i < seedArtistNames.length && unseenToResolve.length < 2; i += 1) {
        const name = seedArtistNames[i];
        const normArt = deezer.normalizeArtist(name);
        const aKey = artistNameToKey[normArt] || ('name:' + normArt);
        const hasMbid = Boolean(aKey && artistKeyToMbid[aKey]);
        const hasVec = Boolean(aKey && vectors.hasGenreFeatures(entityVectors[aKey]));
        if (!hasMbid || !hasVec) {
          unseenToResolve.push({ name: name, normArt: normArt, aKey: aKey, weight: 1 / (i + 1) });
        }
      }
      if (unseenToResolve.length > 0) {
        for (let i = 0; i < unseenToResolve.length; i += 1) {
          const item = unseenToResolve[i];
          let resolvedVec = {};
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
              if (meta.fromSearch) {
                const lbBulk = listenbrainz.fetchArtistMetadataBulk(ctx, [resolvedMbid]);
                if (lbBulk && lbBulk[resolvedMbid]) {
                  resolvedVec = vectorizeExternalArtistMeta(lbBulk[resolvedMbid], item.name);
                }
              }
            }
            if (!vectors.hasGenreFeatures(resolvedVec)) {
              resolvedVec = vectorizeExternalArtistMeta(meta, item.name);
            }
          }
          if (!vectors.hasGenreFeatures(resolvedVec)) {
            resolvedVec = verifyArtistGenreViaDeezer(item.name, null);
          }
          if (vectors.hasGenreFeatures(resolvedVec)) {
            unseenSeedVectors[item.normArt] = resolvedVec;
            seedVecs.push(resolvedVec);
            seedWeights.push(item.weight);
          }
        }
      }

      // Build combined query vector (seed artists + nearest cluster centroid only if genre-aligned >= 0.35)
      let queryVector = seedVecs.length > 0 ? vectors.centroid(seedVecs, seedWeights) : {};
      if (vectors.hasGenreFeatures(queryVector) && clusters.length > 0) {
        let bestCluster = null;
        let bestSim = 0;
        for (let i = 0; i < clusters.length; i += 1) {
          const sim = vectors.genreSimilarity(queryVector, clusters[i].centroid || {});
          if (sim > bestSim) {
            bestSim = sim;
            bestCluster = clusters[i];
          }
        }
        if (bestCluster && bestSim >= 0.35) {
          queryVector = vectors.centroid([queryVector, bestCluster.centroid], [0.75, 0.25]);
        }
      }
      const hasQueryGenre = vectors.hasGenreFeatures(queryVector);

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
          if (!vectors.hasGenreFeatures(candidateBySig[sig].vector) && vectors.hasGenreFeatures(cand.vector)) {
            candidateBySig[sig].vector = cand.vector;
          }
        }
      }

      // Strictly resolve known/verified vector — NEVER fall back unknown candidates to queryVector!
      function resolveCandidateVector(artistName) {
        const primary = deezer.extractPrimaryArtist(artistName || '') || (artistName || '');
        const normArt = deezer.normalizeArtist(primary);
        const aKey = artistNameToKey[normArt] || ('name:' + normArt);
        if (aKey && vectors.hasGenreFeatures(entityVectors[aKey])) {
          return { artistKey: aKey, vector: entityVectors[aKey] };
        }
        if (normArt && vectors.hasGenreFeatures(unseenSeedVectors[normArt])) {
          return { artistKey: aKey, vector: unseenSeedVectors[normArt] };
        }
        if (normArt && vectors.hasGenreFeatures(verifiedCandidateVectors[normArt])) {
          return { artistKey: aKey, vector: verifiedCandidateVectors[normArt] };
        }
        return { artistKey: aKey, vector: {} };
      }

      // Source 2: Content-gated PPMI session-neighbor artists via Deezer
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
        .slice(0, 6);

      let ppmiExpanded = 0;
      for (let i = 0; i < topPpmiNeighbors.length && ppmiExpanded < 4; i += 1) {
        const nk = topPpmiNeighbors[i];
        const nName = artistKeyToName[nk];
        if (!nName) {
          continue;
        }
        const nVec = vectors.hasGenreFeatures(entityVectors[nk]) ? entityVectors[nk] : {};
        if (hasQueryGenre) {
          if (!vectors.hasGenreFeatures(nVec) || vectors.genreSimilarity(nVec, queryVector) < MIN_CLUSTER_GENRE_SIMILARITY) {
            continue;
          }
        }
        ppmiExpanded += 1;
        const dzTracks = deezer.getArtistTopTracks(ctx, nName, 5, {
          resolveIsrcs: false,
          artistId: artistDeezerIdByKey[nk] || undefined,
        });
        for (let t = 0; t < dzTracks.length; t += 1) {
          const dt = dzTracks[t];
          addRelatedCandidate(
            Object.assign(toMornyeTrack(dt, t + 1), {
              artistKey: nk,
              vector: nVec,
              cfScore: clamp(0.55 + Math.min(0.4, neighborScores[nk] / 6), 0.3, 0.95),
            })
          );
        }
      }

      // Source 3: ListenBrainz Labs similar artists + Deezer related artists (verified by OWN genre!)
      const discoveredSimArtists = [];
      const seenSimNames = new Set();

      if (seedArtistMbids.length > 0) {
        const sims = listenbrainz.fetchSimilarArtists(ctx, seedArtistMbids, {
          maxSeedArtists: 3,
          limit: 8,
        });
        for (let i = 0; i < Math.min(sims.length, 6); i += 1) {
          const sim = sims[i];
          const normS = deezer.normalizeArtist(sim.artistName || '');
          if (normS && !seenSimNames.has(normS)) {
            seenSimNames.add(normS);
            discoveredSimArtists.push({
              artistName: sim.artistName,
              artistMbid: sim.artistMbid ? String(sim.artistMbid).toLowerCase() : null,
              deezerId: null,
              score: clamp(sim.score || 0.7, 0.3, 1),
            });
          }
        }
      }

      if (discoveredSimArtists.length < 3 && seedArtistNames.length > 0) {
        const dzRels = deezer.getArtistRelated(ctx, seedArtistNames[0], 5);
        for (let i = 0; i < dzRels.length; i += 1) {
          const rel = dzRels[i];
          const normS = deezer.normalizeArtist(rel.name || '');
          if (normS && !seenSimNames.has(normS)) {
            seenSimNames.add(normS);
            discoveredSimArtists.push({
              artistName: rel.name,
              artistMbid: null,
              deezerId: rel.deezerId || rel.artistId || null,
              score: clamp(rel.score || 0.68, 0.3, 1),
            });
          }
        }
      }

      // Batch-verify discovered similar artists' OWN genres via LB bulk -> Deezer albums -> MB fallback
      const simMbidsToBulk = [];
      for (let i = 0; i < discoveredSimArtists.length; i += 1) {
        const s = discoveredSimArtists[i];
        const existingRes = resolveCandidateVector(s.artistName);
        if (!vectors.hasGenreFeatures(existingRes.vector) && s.artistMbid && isUuid(s.artistMbid)) {
          simMbidsToBulk.push(s.artistMbid);
        }
      }
      if (simMbidsToBulk.length > 0) {
        const simBulkMap = listenbrainz.fetchArtistMetadataBulk(ctx, simMbidsToBulk);
        for (let i = 0; i < discoveredSimArtists.length; i += 1) {
          const s = discoveredSimArtists[i];
          if (s.artistMbid && simBulkMap[s.artistMbid]) {
            const normS = deezer.normalizeArtist(s.artistName);
            const vec = vectorizeExternalArtistMeta(simBulkMap[s.artistMbid], s.artistName);
            if (vectors.hasGenreFeatures(vec)) {
              verifiedCandidateVectors[normS] = vec;
            }
            if (!s.deezerId && simBulkMap[s.artistMbid].deezerArtistId) {
              s.deezerId = simBulkMap[s.artistMbid].deezerArtistId;
            }
          }
        }
      }

      for (let i = 0; i < discoveredSimArtists.length; i += 1) {
        const sim = discoveredSimArtists[i];
        const normS = deezer.normalizeArtist(sim.artistName);
        let resolved = resolveCandidateVector(sim.artistName);

        if (!vectors.hasGenreFeatures(resolved.vector) && hasQueryGenre) {
          let verifiedVec = verifyArtistGenreViaDeezer(sim.artistName, sim.deezerId);
          if (!vectors.hasGenreFeatures(verifiedVec) && sim.artistMbid && relMbBudget.used < relMbBudget.maxRequests) {
            const mbMeta = musicbrainz.getArtistMetadata(
              ctx,
              { mbid: sim.artistMbid, name: sim.artistName },
              { budget: relMbBudget }
            );
            if (mbMeta) {
              verifiedVec = vectorizeExternalArtistMeta(mbMeta, sim.artistName);
            }
          }
          if (vectors.hasGenreFeatures(verifiedVec)) {
            verifiedCandidateVectors[normS] = verifiedVec;
            resolved = { artistKey: resolved.artistKey, vector: verifiedVec };
          }
        }

        if (hasQueryGenre) {
          if (
            !vectors.hasGenreFeatures(resolved.vector) ||
            vectors.genreSimilarity(resolved.vector, queryVector) < MIN_CLUSTER_GENRE_SIMILARITY
          ) {
            continue;
          }
        }

        const dzTracks = deezer.getArtistTopTracks(ctx, sim.artistName, 4, {
          resolveIsrcs: false,
          artistId: sim.deezerId || undefined,
        });
        for (let t = 0; t < dzTracks.length; t += 1) {
          addRelatedCandidate(
            Object.assign(toMornyeTrack(dzTracks[t], t + 1), {
              artistKey: resolved.artistKey,
              vector: resolved.vector,
              cfScore: sim.score,
            })
          );
        }
      }

      // Source 4: Seed artists' own Deezer top tracks (excluding the seed tracks themselves)
      for (let i = 0; i < Math.min(seedArtistNames.length, 2); i += 1) {
        const sArtist = seedArtistNames[i];
        const resolved = resolveCandidateVector(sArtist);
        const dzTracks = deezer.getArtistTopTracks(ctx, sArtist, 6, {
          resolveIsrcs: false,
          artistId: artistDeezerIdByKey[resolved.artistKey] || undefined,
        });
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

      // Source 1: Cached model mixes — STRICTLY gated by genreSimilarity >= 0.30 when queryVector has genre features!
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
            const primaryArt = deezer.extractPrimaryArtist(coerceArtistsString(trk.artists)) || coerceArtistsString(trk.artists).split(',')[0].trim();
            const resolved = resolveCandidateVector(primaryArt);
            if (hasQueryGenre) {
              if (
                !vectors.hasGenreFeatures(resolved.vector) ||
                vectors.genreSimilarity(resolved.vector, queryVector) < MIN_CLUSTER_GENRE_SIMILARITY
              ) {
                continue;
              }
              addRelatedCandidate(
                Object.assign({}, trk, {
                  artistKey: resolved.artistKey,
                  vector: resolved.vector,
                  cfScore: 0.35,
                })
              );
            } else {
              cachedMixBackfill.push(
                Object.assign({}, trk, {
                  artistKey: resolved.artistKey,
                  vector: resolved.vector,
                  cfScore: 0.35,
                })
              );
            }
          }
        }
      }

      const candidates = Object.keys(candidateBySig).map(function (sig) {
        return candidateBySig[sig];
      });
      if (candidates.length === 0 && cachedMixBackfill.length === 0) {
        if (typeof ctx.flushCacheIndex === 'function') {
          ctx.flushCacheIndex();
        }
        return [];
      }

      const scored = scorer.scoreCandidatesForCluster(candidates, queryVector, {
        explorationWeight: state.settings.exploration_weight,
        minContentSimilarity: hasQueryGenre ? MIN_CLUSTER_GENRE_SIMILARITY : 0,
        useCircadian: false,
        ppmiMatrix: artistPpmi,
        seedKeys: seedArtistKeys,
        fatigueScores: fatigueScores,
      });

      let reranked = mmr.mmrRerank(scored, {
        explorationWeight: state.settings.exploration_weight,
        limit: limit,
        maxPerArtist: 2,
        dedupeId: true,
        anchorVector: hasQueryGenre ? queryVector : null,
        minAnchorSimilarity: hasQueryGenre ? MIN_CLUSTER_GENRE_SIMILARITY : 0,
      });

      // Relax per-artist cap strictly within genre-verified candidates before returning shorter list
      if (reranked.length < limit && scored.length > reranked.length) {
        reranked = mmr.mmrRerank(scored, {
          explorationWeight: state.settings.exploration_weight,
          limit: limit,
          maxPerArtist: 3,
          dedupeId: true,
          anchorVector: hasQueryGenre ? queryVector : null,
          minAnchorSimilarity: hasQueryGenre ? MIN_CLUSTER_GENRE_SIMILARITY : 0,
        });
      }

      let finalSelection = sequencer.sequenceTracks(reranked, {
        centroid: hasQueryGenre ? queryVector : null,
      });

      // Lower-priority backfill ONLY when query has zero genre features and external sources < limit
      if (!hasQueryGenre && finalSelection.length < limit && cachedMixBackfill.length > 0) {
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
          minContentSimilarity: 0,
          useCircadian: false,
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

      if (typeof ctx.flushCacheIndex === 'function') {
        ctx.flushCacheIndex();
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

      const cacheKey = 'dz:v2:search_tracks:' + deezer.normalizeText(cleanQuery) + ':' + safeLimit;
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
      if (typeof ctx.flushCacheIndex === 'function') {
        ctx.flushCacheIndex();
      }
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
