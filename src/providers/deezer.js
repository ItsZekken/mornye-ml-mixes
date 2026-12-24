'use strict';

/**
 * Synchronous Deezer public API metadata provider.
 *
 * Compatible with Mornye's synchronous Rust QuickJS runtime (ES2020, strictly
 * synchronous execution, zero npm dependencies) and offline unit test mocks.
 */

const DEEZER_BASE = 'https://api.deezer.com';
const USER_AGENT = 'MornyeMLMixes/0.1.0 (https://github.com/ItsZekken/mornye-ml-mixes)';

const TTL_ENTITY_SEC = 14 * 86400; // 14 days for tracks/albums by ID
const TTL_SEARCH_SEC = 7 * 86400; // 7 days for search resolutions
const TTL_ARTIST_LIST_SEC = 3 * 86400; // 3 days for artist top tracks / albums
const TTL_NEGATIVE_SEC = 86400; // 1 day for negative search hits

const DEFAULT_HEADERS = {
  Accept: 'application/json',
  'User-Agent': USER_AGENT,
};

const PENALTY_TERMS_RE = /\b(karaoke|tribute|cover version|instrumental version|made famous by|8[- ]?bit|lullaby|ringtone)\b/i;

function safeLog(ctx, level, message) {
  try {
    if (ctx && ctx.log && typeof ctx.log[level] === 'function') {
      ctx.log[level]('[deezer] ' + message);
    }
  } catch (_) {
    // Never propagate logging failures.
  }
}

function safeSleep(ctx, ms) {
  const duration = Math.max(0, Math.min(Number(ms) || 0, 5000));
  if (duration <= 0) {
    return;
  }
  try {
    if (ctx && typeof ctx.sleep === 'function') {
      ctx.sleep(duration);
    }
  } catch (_) {
    // Ignore sleep errors in mocks/runtimes without sleep.
  }
}

function safeCacheGet(ctx, key) {
  if (!ctx || typeof ctx.cacheGet !== 'function') {
    return { hit: false, value: undefined };
  }
  try {
    const raw = ctx.cacheGet(key);
    if (raw === undefined || raw === null) {
      return { hit: false, value: undefined };
    }
    let parsed = raw;
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      if (!trimmed) {
        return { hit: false, value: undefined };
      }
      if (trimmed.charAt(0) === '{' || trimmed.charAt(0) === '[') {
        try {
          parsed = JSON.parse(trimmed);
        } catch (_) {
          parsed = raw;
        }
      }
    }
    if (parsed && typeof parsed === 'object' && parsed.__dzCache === 1) {
      return { hit: true, value: parsed.v };
    }
    return { hit: true, value: parsed };
  } catch (err) {
    safeLog(ctx, 'warn', 'cacheGet failed for ' + key + ': ' + String(err && err.message ? err.message : err));
    return { hit: false, value: undefined };
  }
}

function safeCacheSet(ctx, key, value, ttlSec) {
  if (!ctx || typeof ctx.cacheSet !== 'function') {
    return;
  }
  const ttl = Number(ttlSec);
  if (!Number.isFinite(ttl) || ttl <= 0) {
    return;
  }
  try {
    ctx.cacheSet(key, { __dzCache: 1, v: value }, ttl);
  } catch (err) {
    safeLog(ctx, 'warn', 'cacheSet failed for ' + key + ': ' + String(err && err.message ? err.message : err));
  }
}

function cleanString(value) {
  if (typeof value !== 'string') {
    return '';
  }
  return value.trim();
}

function parseNumericId(value) {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    return String(Math.floor(value));
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (/^\d+$/.test(trimmed)) {
      return trimmed;
    }
  }
  return null;
}

function parseYear(dateStr) {
  if (typeof dateStr !== 'string' || !dateStr.trim()) {
    return null;
  }
  const match = dateStr.trim().match(/^(\d{4})/);
  if (!match) {
    return null;
  }
  const year = Number(match[1]);
  return Number.isFinite(year) && year >= 1900 && year <= 2100 ? year : null;
}

/**
 * Strips Unicode diacritics (e.g., "Björk" -> "Bjork", "Café" -> "Cafe").
 *
 * @param {string} str
 * @returns {string}
 */
function stripDiacritics(str) {
  return String(str || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

/**
 * Strips featured-artist clauses from a track title or artist string.
 *
 * @param {string} str
 * @returns {string}
 */
function stripFeat(str) {
  return String(str || '')
    .replace(/\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s+[^\)\]]+[\)\]]/gi, ' ')
    .replace(/\s+(?:feat\.?|ft\.?|featuring)\s+.+$/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Strips common remaster/edition/version suffixes from track or album titles.
 *
 * @param {string} str
 * @returns {string}
 */
function stripEditionTags(str) {
  const editionKeywords =
    '(?:\\d{4}\\s+)?(?:' +
    'remaster(?:ed)?(?:\\s+\\d{4})?(?:\\s+version)?|' +
    'deluxe(?:\\s+edition|\\s+version)?|' +
    'super\\s+deluxe(?:\\s+edition)?|' +
    'expanded(?:\\s+edition)?|' +
    'special(?:\\s+edition)?|' +
    'anniversary(?:\\s+edition)?|' +
    'collector\'?s?\\s+edition|' +
    'bonus\\s+track(?:s)?(?:\\s+version|\\s+edition)?|' +
    'radio\\s+edit|' +
    'single\\s+version|' +
    'album\\s+version|' +
    'explicit(?:\\s+version)?|' +
    'clean(?:\\s+version)?|' +
    'mono(?:\\s+version)?|' +
    'stereo(?:\\s+version)?|' +
    'original\\s+mix' +
    ')';

  const parenRe = new RegExp('\\s*[\\(\\[]\\s*' + editionKeywords + '\\s*[\\)\\]]', 'gi');
  const dashRe = new RegExp('\\s*[-–—]\\s*' + editionKeywords + '\\s*$', 'gi');

  return String(str || '')
    .replace(parenRe, ' ')
    .replace(dashRe, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Case-folds, strips diacritics, and removes punctuation for robust matching.
 *
 * @param {string} str
 * @returns {string}
 */
function normalizeText(str) {
  return stripDiacritics(str)
    .toLowerCase()
    .replace(/[\u2018\u2019'`]/g, '')
    .replace(/&/g, ' and ')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Normalizes a track or album title by removing feat. clauses, remaster/edition
 * markers, diacritics, and punctuation.
 *
 * @param {string} title
 * @returns {string}
 */
function normalizeTitle(title) {
  return normalizeText(stripEditionTags(stripFeat(title)));
}

/**
 * Normalizes an artist name for matching.
 *
 * @param {string} artist
 * @returns {string}
 */
function normalizeArtist(artist) {
  return normalizeText(stripFeat(artist));
}

/**
 * Computes token-level similarity in [0, 1] between two normalized strings.
 *
 * @param {string} a
 * @param {string} b
 * @returns {number}
 */
function tokenSimilarity(a, b) {
  const na = cleanString(a);
  const nb = cleanString(b);
  if (!na || !nb) {
    return 0;
  }
  if (na === nb) {
    return 1;
  }

  const tokensA = na.split(' ').filter(Boolean);
  const tokensB = nb.split(' ').filter(Boolean);
  const setA = new Set(tokensA);
  const setB = new Set(tokensB);

  let intersection = 0;
  setA.forEach(function (t) {
    if (setB.has(t)) {
      intersection += 1;
    }
  });

  const union = setA.size + setB.size - intersection;
  const jaccard = union > 0 ? intersection / union : 0;
  const dice = (setA.size + setB.size) > 0 ? (2 * intersection) / (setA.size + setB.size) : 0;
  let score = 0.5 * jaccard + 0.5 * dice;

  if (na.indexOf(nb) !== -1 || nb.indexOf(na) !== -1) {
    const lenRatio = Math.min(na.length, nb.length) / Math.max(na.length, nb.length);
    score = Math.max(score, 0.72 + 0.23 * lenRatio);
  }

  return Math.max(0, Math.min(1, score));
}

function getHeaderCaseInsensitive(headers, name) {
  if (!headers || typeof headers !== 'object') {
    return null;
  }
  const target = String(name).toLowerCase();
  const keys = Object.keys(headers);
  for (let i = 0; i < keys.length; i += 1) {
    if (keys[i].toLowerCase() === target) {
      return headers[keys[i]];
    }
  }
  return null;
}

function parseJsonResponse(res) {
  if (!res || typeof res !== 'object') {
    return { ok: false, data: null, parseError: 'Empty response object' };
  }
  if (res.json !== undefined && res.json !== null) {
    if (typeof res.json === 'object') {
      return { ok: true, data: res.json, parseError: null };
    }
    if (typeof res.json === 'string') {
      try {
        return { ok: true, data: JSON.parse(res.json), parseError: null };
      } catch (err) {
        return { ok: false, data: null, parseError: String(err && err.message ? err.message : err) };
      }
    }
  }
  if (res.body === undefined || res.body === null || res.body === '') {
    return { ok: true, data: null, parseError: null };
  }
  if (typeof res.body === 'object') {
    return { ok: true, data: res.body, parseError: null };
  }
  if (typeof res.body === 'string') {
    const trimmed = res.body.trim();
    if (!trimmed) {
      return { ok: true, data: null, parseError: null };
    }
    try {
      return { ok: true, data: JSON.parse(trimmed), parseError: null };
    } catch (err) {
      return { ok: false, data: null, parseError: String(err && err.message ? err.message : err) };
    }
  }
  return { ok: false, data: null, parseError: 'Unsupported response body type' };
}

function dzHttpGet(ctx, pathOrUrl, options) {
  if (!ctx || typeof ctx.httpGet !== 'function') {
    safeLog(ctx, 'error', 'ctx.httpGet is not available');
    return { status: 0, ok: false, data: null, notFound: false, error: 'Missing httpGet in ctx' };
  }

  const opts = options || {};
  const maxRetries = Number.isFinite(opts.maxRetries) ? opts.maxRetries : 1;
  const url = pathOrUrl.indexOf('http://') === 0 || pathOrUrl.indexOf('https://') === 0
    ? pathOrUrl
    : DEEZER_BASE + pathOrUrl;

  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    let res = null;
    try {
      res = ctx.httpGet(url, DEFAULT_HEADERS);
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      safeLog(ctx, 'warn', 'HTTP error on ' + url + ': ' + msg);
      if (attempt < maxRetries) {
        safeSleep(ctx, 400 * (attempt + 1));
        continue;
      }
      return { status: 0, ok: false, data: null, notFound: false, error: msg };
    }

    if (!res || typeof res !== 'object') {
      safeLog(ctx, 'warn', 'Invalid HTTP response for ' + url);
      return { status: 0, ok: false, data: null, notFound: false, error: 'Invalid HTTP response' };
    }

    const status = Number.isFinite(res.status)
      ? res.status
      : (Number.isFinite(res.statusCode) ? res.statusCode : 0);

    if (status === 204 || status === 404) {
      return { status: status, ok: false, data: null, notFound: true, error: 'HTTP ' + status };
    }

    if (status === 429 || (status >= 500 && status <= 599)) {
      const retryAfter = getHeaderCaseInsensitive(res.headers, 'retry-after');
      const retrySec = retryAfter !== null ? Number(retryAfter) : NaN;
      const backoffMs = Number.isFinite(retrySec) && retrySec > 0
        ? Math.min(retrySec * 1000, 2500)
        : 450 * (attempt + 1);
      safeLog(ctx, 'warn', 'HTTP ' + status + ' on ' + url);
      if (attempt < maxRetries) {
        safeSleep(ctx, backoffMs);
        continue;
      }
      return { status: status, ok: false, data: null, notFound: false, error: 'HTTP ' + status };
    }

    if (status < 200 || status >= 300) {
      safeLog(ctx, 'warn', 'Deezer HTTP ' + status + ' on ' + url);
      return { status: status, ok: false, data: null, notFound: false, error: 'HTTP ' + status };
    }

    const parsed = parseJsonResponse(res);
    if (!parsed.ok) {
      safeLog(ctx, 'warn', 'Malformed JSON from ' + url + ': ' + parsed.parseError);
      return { status: status, ok: false, data: null, notFound: false, error: parsed.parseError };
    }

    const data = parsed.data;
    // Deezer signals quota/not-found errors inside HTTP 200 JSON payloads.
    if (data && typeof data === 'object' && data.error && typeof data.error === 'object') {
      const code = Number(data.error.code);
      const errType = cleanString(data.error.type || '');
      const errMsg = cleanString(data.error.message || errType || 'Deezer API error');

      if (code === 4 || errType === 'QuotaException') {
        safeLog(ctx, 'warn', 'Deezer QuotaException on ' + url);
        if (attempt < maxRetries) {
          safeSleep(ctx, 500 * (attempt + 1));
          continue;
        }
        return { status: 429, ok: false, data: null, notFound: false, error: errMsg };
      }

      if (code === 800 || errType === 'DataException') {
        return { status: 404, ok: false, data: null, notFound: true, error: errMsg };
      }

      safeLog(ctx, 'warn', 'Deezer API error (' + code + '): ' + errMsg);
      return { status: status, ok: false, data: null, notFound: false, error: errMsg };
    }

    return { status: status, ok: true, data: data, notFound: false, error: null };
  }

  return { status: 0, ok: false, data: null, notFound: false, error: 'Request failed' };
}

function extractAlbumCovers(albumObj) {
  const obj = albumObj && typeof albumObj === 'object' ? albumObj : {};
  const coverXl = cleanString(obj.cover_xl || '') || null;
  const coverBig = cleanString(obj.cover_big || '') || null;
  const coverMedium = cleanString(obj.cover_medium || '') || null;
  const coverSmall = cleanString(obj.cover_small || '') || null;
  const coverDefault = cleanString(obj.cover || '') || null;
  const best = coverXl || coverBig || coverMedium || coverDefault || coverSmall || null;
  return {
    cover: best,
    coverUrl: best,
    coverXl: coverXl,
    coverBig: coverBig,
    coverMedium: coverMedium,
  };
}

function extractArtistPicture(artistObj) {
  const obj = artistObj && typeof artistObj === 'object' ? artistObj : {};
  const xl = cleanString(obj.picture_xl || '') || null;
  const big = cleanString(obj.picture_big || '') || null;
  const medium = cleanString(obj.picture_medium || '') || null;
  const fallback = cleanString(obj.picture || obj.picture_small || '') || null;
  return xl || big || medium || fallback || null;
}

function extractContributors(raw, primaryArtistName) {
  const names = [];
  const seen = new Set();

  function addName(n) {
    const clean = cleanString(n);
    const key = clean.toLowerCase();
    if (clean && !seen.has(key)) {
      seen.add(key);
      names.push(clean);
    }
  }

  if (primaryArtistName) {
    addName(primaryArtistName);
  }
  if (raw && Array.isArray(raw.contributors)) {
    for (let i = 0; i < raw.contributors.length; i += 1) {
      const c = raw.contributors[i];
      if (c && typeof c === 'object' && c.name) {
        addName(c.name);
      }
    }
  }
  return names;
}

function normalizeTrack(raw, albumFallback) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const id = parseNumericId(raw.id);
  if (!id) {
    return null;
  }

  const artistObj = raw.artist && typeof raw.artist === 'object' ? raw.artist : {};
  const albumObj = raw.album && typeof raw.album === 'object'
    ? raw.album
    : (albumFallback && typeof albumFallback === 'object' ? albumFallback : {});

  const artistName = cleanString(artistObj.name || (albumFallback && albumFallback.artistName) || '');
  const artistId = parseNumericId(artistObj.id) || (albumFallback && albumFallback.artistId) || null;
  const albumTitle = cleanString(albumObj.title || (albumFallback && albumFallback.title) || '');
  const albumId = parseNumericId(albumObj.id) || (albumFallback && albumFallback.albumId) || null;

  const coversFromTrackAlbum = extractAlbumCovers(albumObj);
  const cover =
    coversFromTrackAlbum.cover ||
    (albumFallback && (albumFallback.coverUrl || albumFallback.cover)) ||
    null;
  const coverXl = coversFromTrackAlbum.coverXl || (albumFallback && albumFallback.coverXl) || null;
  const coverBig = coversFromTrackAlbum.coverBig || (albumFallback && albumFallback.coverBig) || null;
  const coverMedium = coversFromTrackAlbum.coverMedium || (albumFallback && albumFallback.coverMedium) || null;

  const durationNum = Number(raw.duration);
  const duration = Number.isFinite(durationNum) && durationNum >= 0 ? Math.round(durationNum) : 0;
  const isrc = cleanString(raw.isrc || '').toUpperCase() || null;

  const releaseDate =
    cleanString(raw.release_date || '') ||
    cleanString(albumObj.release_date || '') ||
    (albumFallback && albumFallback.releaseDate) ||
    null;

  const trackPos = Number(raw.track_position);
  const discNum = Number(raw.disk_number);

  return {
    deezerId: id,
    id: id,
    title: cleanString(raw.title || ''),
    titleShort: cleanString(raw.title_short || raw.title || ''),
    artist: artistName,
    artistName: artistName,
    artistId: artistId,
    artists: extractContributors(raw, artistName),
    album: albumTitle,
    albumTitle: albumTitle,
    albumId: albumId,
    duration: duration,
    durationSec: duration,
    durationMs: duration * 1000,
    isrc: isrc,
    trackNumber: Number.isFinite(trackPos) && trackPos > 0 ? Math.floor(trackPos) : null,
    discNumber: Number.isFinite(discNum) && discNum > 0 ? Math.floor(discNum) : null,
    releaseDate: releaseDate,
    year: parseYear(releaseDate),
    explicit: Boolean(raw.explicit_lyrics),
    rank: Number.isFinite(Number(raw.rank)) ? Number(raw.rank) : 0,
    previewUrl: cleanString(raw.preview || '') || null,
    link: cleanString(raw.link || '') || null,
    cover: cover,
    coverUrl: cover,
    coverXl: coverXl,
    coverBig: coverBig,
    coverMedium: coverMedium,
  };
}

function normalizeAlbum(raw, artistFallback) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const id = parseNumericId(raw.id);
  if (!id) {
    return null;
  }

  const artistObj = raw.artist && typeof raw.artist === 'object' ? raw.artist : {};
  const artistName = cleanString(artistObj.name || (artistFallback && artistFallback.name) || '');
  const artistId = parseNumericId(artistObj.id) || (artistFallback && artistFallback.artistId) || null;
  const covers = extractAlbumCovers(raw);

  const genres = [];
  const seenGenres = new Set();
  if (raw.genres && Array.isArray(raw.genres.data)) {
    for (let i = 0; i < raw.genres.data.length; i += 1) {
      const g = raw.genres.data[i];
      const gName = cleanString(g && g.name ? g.name : '');
      const key = gName.toLowerCase();
      if (gName && !seenGenres.has(key)) {
        seenGenres.add(key);
        genres.push(gName);
      }
    }
  }

  const releaseDate = cleanString(raw.release_date || '') || null;
  const nbTracks = Number(raw.nb_tracks);
  const durationNum = Number(raw.duration);

  return {
    deezerId: id,
    albumId: id,
    id: id,
    title: cleanString(raw.title || ''),
    artist: artistName,
    artistName: artistName,
    artistId: artistId,
    releaseDate: releaseDate,
    year: parseYear(releaseDate),
    genres: genres,
    genre: genres.length > 0 ? genres[0] : null,
    label: cleanString(raw.label || '') || null,
    trackCount: Number.isFinite(nbTracks) && nbTracks >= 0 ? Math.floor(nbTracks) : null,
    duration: Number.isFinite(durationNum) && durationNum >= 0 ? Math.round(durationNum) : null,
    recordType: cleanString(raw.record_type || '') || null,
    upc: cleanString(raw.upc || '') || null,
    explicit: Boolean(raw.explicit_lyrics),
    link: cleanString(raw.link || '') || null,
    cover: covers.cover,
    coverUrl: covers.coverUrl,
    coverXl: covers.coverXl,
    coverBig: covers.coverBig,
    coverMedium: covers.coverMedium,
  };
}

/**
 * Scores a Deezer track candidate against `{ title, artist, album }`.
 *
 * @param {{ title?: string, artist?: string, album?: string }} query
 * @param {object} candidate
 * @returns {number}
 */
function scoreTrackMatch(query, candidate) {
  if (!query || !candidate) {
    return 0;
  }
  const qTitle = normalizeTitle(query.title || '');
  const qArtist = normalizeArtist(query.artist || '');
  const qAlbum = normalizeTitle(query.album || '');

  const cTitle = normalizeTitle(candidate.title || candidate.titleShort || '');
  const cArtist = normalizeArtist(candidate.artistName || candidate.artist || '');
  const cAlbum = normalizeTitle(candidate.albumTitle || candidate.album || '');

  if (!qTitle && !qArtist) {
    return 0;
  }

  const titleSim = qTitle ? tokenSimilarity(qTitle, cTitle) : 1;
  const artistSim = qArtist ? tokenSimilarity(qArtist, cArtist) : 1;
  const albumSim = qAlbum && cAlbum ? tokenSimilarity(qAlbum, cAlbum) : 0;

  // Reject candidates whose artist is completely different when an artist was specified.
  if (qArtist && artistSim < 0.25) {
    return artistSim * 0.4;
  }
  if (qTitle && titleSim < 0.25) {
    return titleSim * 0.4;
  }

  let score;
  if (qTitle && qArtist && qAlbum) {
    score = 0.50 * titleSim + 0.38 * artistSim + 0.12 * albumSim;
  } else if (qTitle && qArtist) {
    score = 0.55 * titleSim + 0.45 * artistSim;
  } else if (qTitle) {
    score = titleSim;
  } else {
    score = artistSim;
  }

  // Penalize karaoke/tribute/cover mismatches unless the query itself asked for them.
  const rawQuery = (query.title || '') + ' ' + (query.artist || '') + ' ' + (query.album || '');
  const rawCand = (candidate.title || '') + ' ' + (candidate.artistName || '') + ' ' + (candidate.albumTitle || '');
  if (!PENALTY_TERMS_RE.test(rawQuery) && PENALTY_TERMS_RE.test(rawCand)) {
    score -= 0.35;
  }

  // Slight tie-breaker bonus for popular canonical tracks.
  if (candidate.rank && candidate.rank > 100000) {
    score += 0.02;
  }

  return Math.max(0, Math.min(1, score));
}

/**
 * Scores a Deezer album candidate against `{ title, artist }`.
 *
 * @param {{ title?: string, artist?: string }} query
 * @param {object} candidate
 * @returns {number}
 */
function scoreAlbumMatch(query, candidate) {
  if (!query || !candidate) {
    return 0;
  }
  const qTitle = normalizeTitle(query.title || '');
  const qArtist = normalizeArtist(query.artist || '');
  const cTitle = normalizeTitle(candidate.title || '');
  const cArtist = normalizeArtist(candidate.artistName || candidate.artist || '');

  if (!qTitle && !qArtist) {
    return 0;
  }

  const titleSim = qTitle ? tokenSimilarity(qTitle, cTitle) : 1;
  const artistSim = qArtist ? tokenSimilarity(qArtist, cArtist) : 1;

  if (qArtist && artistSim < 0.25) {
    return artistSim * 0.4;
  }
  if (qTitle && titleSim < 0.25) {
    return titleSim * 0.4;
  }

  let score = qTitle && qArtist ? (0.55 * titleSim + 0.45 * artistSim) : (qTitle ? titleSim : artistSim);

  const rawQuery = (query.title || '') + ' ' + (query.artist || '');
  const rawCand = (candidate.title || '') + ' ' + (candidate.artistName || '');
  if (!PENALTY_TERMS_RE.test(rawQuery) && PENALTY_TERMS_RE.test(rawCand)) {
    score -= 0.35;
  }

  if (candidate.recordType === 'album') {
    score += 0.03;
  }

  return Math.max(0, Math.min(1, score));
}

function sanitizeQueryValue(value) {
  return cleanString(value).replace(/"/g, ' ').replace(/\s+/g, ' ').trim();
}

/**
 * Resolves full Deezer track metadata by numeric track ID (including ISRC, duration,
 * album, artist, and high-res cover).
 *
 * @param {object} ctx
 * @param {string|number} trackId
 * @param {object} [options]
 * @returns {object|null}
 */
function getTrackById(ctx, trackId, options) {
  const id = parseNumericId(trackId);
  if (!id) {
    return null;
  }

  const opts = options || {};
  const cacheKey = 'dz:track:' + id;
  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit) {
      return cached.value;
    }
  }

  const res = dzHttpGet(ctx, '/track/' + encodeURIComponent(id), { maxRetries: 1 });
  if (!res.ok || !res.data || typeof res.data !== 'object') {
    if (res.notFound) {
      safeCacheSet(ctx, cacheKey, null, TTL_NEGATIVE_SEC);
    }
    return null;
  }

  const normalized = normalizeTrack(res.data, null);
  if (normalized) {
    safeCacheSet(ctx, cacheKey, normalized, TTL_ENTITY_SEC);
  }
  return normalized;
}

/**
 * Resolves the best-matching Deezer track for `{ title, artist, album }`.
 * Fetches `/track/{id}` when needed to populate `isrc`.
 *
 * @param {object} ctx
 * @param {{ title?: string, artist?: string, album?: string }} query
 * @param {object} [options]
 * @returns {object|null}
 */
function searchTrack(ctx, query, options) {
  const q = query && typeof query === 'object' ? query : {};
  const title = cleanString(q.title || q.trackName || '');
  const artist = cleanString(q.artist || q.artistName || '');
  const album = cleanString(q.album || q.releaseName || '');

  if (!title && !artist) {
    return null;
  }

  const opts = options || {};
  const fetchIsrc = opts.fetchIsrc !== false;
  const minScore = Number.isFinite(opts.minScore) ? opts.minScore : 0.45;
  const cacheKey =
    'dz:search:track:' +
    normalizeArtist(artist) + '|' +
    normalizeTitle(title) + '|' +
    normalizeTitle(album);

  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit) {
      const hitVal = cached.value;
      if (hitVal && fetchIsrc && !hitVal.isrc && hitVal.deezerId) {
        const enriched = getTrackById(ctx, hitVal.deezerId, opts);
        if (enriched) {
          const merged = Object.assign({}, hitVal, enriched, { matchScore: hitVal.matchScore });
          safeCacheSet(ctx, cacheKey, merged, TTL_SEARCH_SEC);
          return merged;
        }
      }
      return hitVal;
    }
  }

  const cleanT = sanitizeQueryValue(stripEditionTags(stripFeat(title)));
  const cleanA = sanitizeQueryValue(stripFeat(artist));

  let rows = [];

  // 1. Structured query when both artist and title are provided.
  if (cleanA && cleanT) {
    const strictQuery = 'artist:"' + cleanA + '" track:"' + cleanT + '"';
    const strictRes = dzHttpGet(ctx, '/search/track?q=' + encodeURIComponent(strictQuery) + '&limit=10', { maxRetries: 1 });
    if (strictRes.ok && strictRes.data && Array.isArray(strictRes.data.data)) {
      rows = strictRes.data.data;
    }
  }

  // 2. Broad fallback query if structured search returned no candidates.
  if (rows.length === 0) {
    const broadParts = [];
    if (cleanA) {
      broadParts.push(cleanA);
    }
    if (cleanT) {
      broadParts.push(cleanT);
    }
    const broadQuery = broadParts.join(' ');
    if (broadQuery) {
      const broadRes = dzHttpGet(ctx, '/search/track?q=' + encodeURIComponent(broadQuery) + '&limit=10', { maxRetries: 1 });
      if (broadRes.ok && broadRes.data && Array.isArray(broadRes.data.data)) {
        rows = broadRes.data.data;
      }
    }
  }

  let best = null;
  let bestScore = -1;

  for (let i = 0; i < rows.length; i += 1) {
    const normalized = normalizeTrack(rows[i], null);
    if (!normalized) {
      continue;
    }
    const score = scoreTrackMatch({ title: title, artist: artist, album: album }, normalized);
    if (score > bestScore) {
      bestScore = score;
      best = normalized;
    }
  }

  if (!best || bestScore < minScore) {
    safeCacheSet(ctx, cacheKey, null, TTL_NEGATIVE_SEC);
    return null;
  }

  let result = Object.assign({}, best, { matchScore: bestScore });

  // Fetch /track/{id} when needed to resolve ISRC and full track metadata.
  if (fetchIsrc && !result.isrc && result.deezerId) {
    const full = getTrackById(ctx, result.deezerId, opts);
    if (full) {
      result = Object.assign({}, result, full, { matchScore: bestScore });
    }
  }

  safeCacheSet(ctx, cacheKey, result, TTL_SEARCH_SEC);
  return result;
}

function getAlbumById(ctx, albumId, options) {
  const id = parseNumericId(albumId);
  if (!id) {
    return null;
  }

  const opts = options || {};
  const cacheKey = 'dz:album:' + id;
  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit) {
      return cached.value;
    }
  }

  const res = dzHttpGet(ctx, '/album/' + encodeURIComponent(id), { maxRetries: 1 });
  if (!res.ok || !res.data || typeof res.data !== 'object') {
    if (res.notFound) {
      safeCacheSet(ctx, cacheKey, null, TTL_NEGATIVE_SEC);
    }
    return null;
  }

  const normalized = normalizeAlbum(res.data, null);
  if (normalized) {
    // Also preserve embedded tracks raw count if needed later, without bloating cached object.
    safeCacheSet(ctx, cacheKey, normalized, TTL_ENTITY_SEC);
  }
  return { album: normalized, rawData: res.data };
}

/**
 * Resolves a Deezer album with high-res cover, release year, genre/label, and albumId.
 *
 * @param {object} ctx
 * @param {{ title?: string, artist?: string }} query
 * @param {object} [options]
 * @returns {object|null}
 */
function searchAlbum(ctx, query, options) {
  const q = query && typeof query === 'object' ? query : {};
  const title = cleanString(q.title || q.album || q.releaseName || q.releaseGroupName || '');
  const artist = cleanString(q.artist || q.artistName || '');

  if (!title && !artist) {
    return null;
  }

  const opts = options || {};
  const fetchDetails = opts.fetchDetails !== false;
  const minScore = Number.isFinite(opts.minScore) ? opts.minScore : 0.45;
  const cacheKey = 'dz:search:album:' + normalizeArtist(artist) + '|' + normalizeTitle(title);

  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit) {
      return cached.value;
    }
  }

  const cleanT = sanitizeQueryValue(stripEditionTags(stripFeat(title)));
  const cleanA = sanitizeQueryValue(stripFeat(artist));

  let rows = [];

  if (cleanA && cleanT) {
    const strictQuery = 'artist:"' + cleanA + '" album:"' + cleanT + '"';
    const strictRes = dzHttpGet(ctx, '/search/album?q=' + encodeURIComponent(strictQuery) + '&limit=10', { maxRetries: 1 });
    if (strictRes.ok && strictRes.data && Array.isArray(strictRes.data.data)) {
      rows = strictRes.data.data;
    }
  }

  if (rows.length === 0) {
    const broadParts = [];
    if (cleanA) {
      broadParts.push(cleanA);
    }
    if (cleanT) {
      broadParts.push(cleanT);
    }
    const broadQuery = broadParts.join(' ');
    if (broadQuery) {
      const broadRes = dzHttpGet(ctx, '/search/album?q=' + encodeURIComponent(broadQuery) + '&limit=10', { maxRetries: 1 });
      if (broadRes.ok && broadRes.data && Array.isArray(broadRes.data.data)) {
        rows = broadRes.data.data;
      }
    }
  }

  let best = null;
  let bestScore = -1;

  for (let i = 0; i < rows.length; i += 1) {
    const normalized = normalizeAlbum(rows[i], null);
    if (!normalized) {
      continue;
    }
    const score = scoreAlbumMatch({ title: title, artist: artist }, normalized);
    if (score > bestScore) {
      bestScore = score;
      best = normalized;
    }
  }

  if (!best || bestScore < minScore) {
    safeCacheSet(ctx, cacheKey, null, TTL_NEGATIVE_SEC);
    return null;
  }

  let result = Object.assign({}, best, { matchScore: bestScore });

  // Fetch /album/{id} to obtain release year, genres, and label.
  if (fetchDetails && result.albumId) {
    const detail = getAlbumById(ctx, result.albumId, opts);
    const fullAlbum = detail && detail.album ? detail.album : detail;
    if (fullAlbum && fullAlbum.albumId) {
      result = Object.assign({}, result, fullAlbum, { matchScore: bestScore });
    }
  }

  safeCacheSet(ctx, cacheKey, result, TTL_SEARCH_SEC);
  return result;
}

/**
 * Resolves the ISRC for a single Deezer track object or numeric track ID.
 *
 * @param {object} ctx
 * @param {object|string|number} trackOrId
 * @param {object} [options]
 * @returns {string|null}
 */
function resolveTrackIsrc(ctx, trackOrId, options) {
  if (!trackOrId) {
    return null;
  }
  if (typeof trackOrId === 'object' && trackOrId.isrc) {
    return cleanString(trackOrId.isrc).toUpperCase() || null;
  }
  const id = typeof trackOrId === 'object'
    ? (trackOrId.deezerId || trackOrId.id)
    : trackOrId;
  const full = getTrackById(ctx, id, options);
  return full && full.isrc ? full.isrc : null;
}

/**
 * Enriches an array of normalized Deezer tracks with ISRCs via cached `/track/{id}` lookups.
 *
 * @param {object} ctx
 * @param {Array<object>} tracks
 * @param {object} [options]
 * @returns {Array<object>}
 */
function enrichTracksWithIsrc(ctx, tracks, options) {
  if (!Array.isArray(tracks) || tracks.length === 0) {
    return [];
  }
  const opts = options || {};
  const maxLookups = Number.isFinite(opts.maxLookups) && opts.maxLookups >= 0
    ? Math.floor(opts.maxLookups)
    : 25;

  let lookupsUsed = 0;
  const out = [];

  for (let i = 0; i < tracks.length; i += 1) {
    const track = tracks[i];
    if (!track || typeof track !== 'object') {
      continue;
    }
    if (track.isrc || !track.deezerId || lookupsUsed >= maxLookups) {
      out.push(track);
      continue;
    }
    lookupsUsed += 1;
    const full = getTrackById(ctx, track.deezerId, opts);
    if (full) {
      out.push(Object.assign({}, track, {
        isrc: full.isrc || track.isrc,
        trackNumber: full.trackNumber || track.trackNumber,
        discNumber: full.discNumber || track.discNumber,
        duration: full.duration || track.duration,
        durationSec: full.durationSec || track.durationSec,
        durationMs: full.durationMs || track.durationMs,
        artists: full.artists && full.artists.length > 0 ? full.artists : track.artists,
      }));
    } else {
      out.push(track);
    }
  }

  return out;
}

/**
 * Fetches full verified album metadata and tracklist (`GET /album/{id}` + `/album/{id}/tracks`)
 * with duration, track number, disc number, cover, and optional ISRC resolution.
 *
 * @param {object} ctx
 * @param {string|number} albumId
 * @param {object} [options]
 * @returns {{ album: object|null, tracks: Array<object> }}
 */
function getAlbumTracks(ctx, albumId, options) {
  const id = parseNumericId(albumId);
  if (!id) {
    return { album: null, tracks: [] };
  }

  const opts = options || {};
  const resolveIsrcs = Boolean(opts.resolveIsrcs);
  const cacheKey = 'dz:album_tracks:' + id;

  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && cached.value && typeof cached.value === 'object') {
      let cachedTracks = Array.isArray(cached.value.tracks) ? cached.value.tracks : [];
      if (resolveIsrcs && cachedTracks.length > 0) {
        cachedTracks = enrichTracksWithIsrc(ctx, cachedTracks, opts);
      }
      return {
        album: cached.value.album || null,
        tracks: cachedTracks,
      };
    }
  }

  // 1. Fetch album details (/album/{id}).
  const albumDetailRes = dzHttpGet(ctx, '/album/' + encodeURIComponent(id), { maxRetries: 1 });
  let album = null;
  let embeddedRawTracks = [];
  if (albumDetailRes.ok && albumDetailRes.data && typeof albumDetailRes.data === 'object') {
    album = normalizeAlbum(albumDetailRes.data, null);
    if (album) {
      safeCacheSet(ctx, 'dz:album:' + id, album, TTL_ENTITY_SEC);
    }
    if (albumDetailRes.data.tracks && Array.isArray(albumDetailRes.data.tracks.data)) {
      embeddedRawTracks = albumDetailRes.data.tracks.data;
    }
  }

  // 2. Fetch full paginated tracklist (/album/{id}/tracks).
  const rawTracks = [];
  const maxPages = 5;
  const pageSize = 100;

  for (let page = 0; page < maxPages; page += 1) {
    const index = page * pageSize;
    const url = '/album/' + encodeURIComponent(id) + '/tracks?limit=' + pageSize + '&index=' + index;
    const tracksRes = dzHttpGet(ctx, url, { maxRetries: 1 });
    if (!tracksRes.ok || !tracksRes.data || !Array.isArray(tracksRes.data.data)) {
      break;
    }
    const pageRows = tracksRes.data.data;
    for (let i = 0; i < pageRows.length; i += 1) {
      rawTracks.push(pageRows[i]);
    }
    const total = Number(tracksRes.data.total);
    if (pageRows.length < pageSize || !tracksRes.data.next || (Number.isFinite(total) && rawTracks.length >= total)) {
      break;
    }
  }

  const sourceRows = rawTracks.length > 0 ? rawTracks : embeddedRawTracks;
  let tracks = [];

  for (let i = 0; i < sourceRows.length; i += 1) {
    const normalized = normalizeTrack(sourceRows[i], album);
    if (!normalized) {
      continue;
    }
    if (normalized.trackNumber === null) {
      normalized.trackNumber = i + 1;
    }
    if (normalized.discNumber === null) {
      normalized.discNumber = 1;
    }
    tracks.push(normalized);
  }

  if (resolveIsrcs && tracks.length > 0) {
    tracks = enrichTracksWithIsrc(ctx, tracks, opts);
  }

  const payload = { album: album, tracks: tracks };
  if (album || tracks.length > 0) {
    safeCacheSet(ctx, cacheKey, payload, TTL_ENTITY_SEC);
  } else if (albumDetailRes.notFound) {
    safeCacheSet(ctx, cacheKey, payload, TTL_NEGATIVE_SEC);
  }

  return payload;
}

/**
 * Resolves a Deezer artist by name.
 *
 * @param {object} ctx
 * @param {string} artistName
 * @param {object} [options]
 * @returns {object|null}
 */
function searchArtist(ctx, artistName, options) {
  const cleanName = cleanString(artistName);
  if (!cleanName) {
    return null;
  }

  const opts = options || {};
  const cacheKey = 'dz:search:artist:' + normalizeArtist(cleanName);
  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit) {
      return cached.value;
    }
  }

  const query = sanitizeQueryValue(stripFeat(cleanName));
  const res = dzHttpGet(ctx, '/search/artist?q=' + encodeURIComponent(query) + '&limit=8', { maxRetries: 1 });
  if (!res.ok || !res.data || !Array.isArray(res.data.data)) {
    return null;
  }

  const rows = res.data.data;
  const targetNorm = normalizeArtist(cleanName);
  let best = null;
  let bestScore = -1;

  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const id = parseNumericId(row && row.id);
    if (!id) {
      continue;
    }
    const name = cleanString(row.name || '');
    const sim = tokenSimilarity(targetNorm, normalizeArtist(name));
    const fanBonus = Number(row.nb_fan) > 10000 ? 0.03 : 0;
    const score = sim + fanBonus;
    if (score > bestScore) {
      bestScore = score;
      best = {
        deezerId: id,
        artistId: id,
        id: id,
        name: name,
        pictureUrl: extractArtistPicture(row),
        nbAlbum: Number.isFinite(Number(row.nb_album)) ? Number(row.nb_album) : null,
        nbFan: Number.isFinite(Number(row.nb_fan)) ? Number(row.nb_fan) : null,
        link: cleanString(row.link || '') || null,
        matchScore: Math.min(1, sim),
      };
    }
  }

  if (!best || best.matchScore < 0.45) {
    safeCacheSet(ctx, cacheKey, null, TTL_NEGATIVE_SEC);
    return null;
  }

  safeCacheSet(ctx, cacheKey, best, TTL_SEARCH_SEC);
  return best;
}

function resolveArtistIdentity(ctx, artistNameOrId, options) {
  const directId = parseNumericId(artistNameOrId);
  if (directId) {
    return { artistId: directId, name: '' };
  }
  if (artistNameOrId && typeof artistNameOrId === 'object') {
    const objId = parseNumericId(artistNameOrId.artistId || artistNameOrId.deezerId || artistNameOrId.id);
    const objName = cleanString(artistNameOrId.name || artistNameOrId.artistName || artistNameOrId.artist || '');
    if (objId) {
      return { artistId: objId, name: objName };
    }
    if (objName) {
      const found = searchArtist(ctx, objName, options);
      return found ? { artistId: found.artistId, name: found.name } : null;
    }
    return null;
  }
  if (typeof artistNameOrId === 'string') {
    const found = searchArtist(ctx, artistNameOrId, options);
    return found ? { artistId: found.artistId, name: found.name } : null;
  }
  return null;
}

/**
 * Fetches top tracks for an artist by Deezer artist ID or artist name.
 *
 * @param {object} ctx
 * @param {string|number|object} artistNameOrId
 * @param {number} [limit=10]
 * @param {object} [options]
 * @returns {Array<object>}
 */
function getArtistTopTracks(ctx, artistNameOrId, limit, options) {
  const opts = options || {};
  const identity = resolveArtistIdentity(ctx, artistNameOrId, opts);
  if (!identity || !identity.artistId) {
    return [];
  }

  const parsedLimit = Number(limit);
  const safeLimit = Number.isFinite(parsedLimit) && parsedLimit > 0
    ? Math.min(Math.floor(parsedLimit), 50)
    : 10;

  const cacheKey = 'dz:artist_top:' + identity.artistId + ':' + safeLimit;
  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      return opts.resolveIsrcs ? enrichTracksWithIsrc(ctx, cached.value, opts) : cached.value;
    }
  }

  const url = '/artist/' + encodeURIComponent(identity.artistId) + '/top?limit=' + safeLimit;
  const res = dzHttpGet(ctx, url, { maxRetries: 1 });
  if (!res.ok || !res.data || !Array.isArray(res.data.data)) {
    return [];
  }

  const rows = res.data.data;
  let tracks = [];
  for (let i = 0; i < rows.length; i += 1) {
    const normalized = normalizeTrack(rows[i], null);
    if (normalized) {
      tracks.push(normalized);
    }
  }

  if (opts.resolveIsrcs && tracks.length > 0) {
    tracks = enrichTracksWithIsrc(ctx, tracks, opts);
  }

  safeCacheSet(ctx, cacheKey, tracks, TTL_ARTIST_LIST_SEC);
  return tracks;
}

/**
 * Fetches albums for an artist by Deezer artist ID or artist name.
 *
 * @param {object} ctx
 * @param {string|number|object} artistNameOrId
 * @param {number} [limit=10]
 * @param {object} [options]
 * @returns {Array<object>}
 */
function getArtistAlbums(ctx, artistNameOrId, limit, options) {
  const opts = options || {};
  const identity = resolveArtistIdentity(ctx, artistNameOrId, opts);
  if (!identity || !identity.artistId) {
    return [];
  }

  const parsedLimit = Number(limit);
  const safeLimit = Number.isFinite(parsedLimit) && parsedLimit > 0
    ? Math.min(Math.floor(parsedLimit), 50)
    : 10;

  const cacheKey = 'dz:artist_albums:' + identity.artistId + ':' + safeLimit;
  let albums = null;

  if (!opts.bypassCache) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      albums = cached.value;
    }
  }

  if (albums === null) {
    const url = '/artist/' + encodeURIComponent(identity.artistId) + '/albums?limit=' + safeLimit;
    const res = dzHttpGet(ctx, url, { maxRetries: 1 });
    if (!res.ok || !res.data || !Array.isArray(res.data.data)) {
      return [];
    }

    albums = [];
    const rows = res.data.data;
    for (let i = 0; i < rows.length; i += 1) {
      const normalized = normalizeAlbum(rows[i], identity);
      if (normalized) {
        albums.push(normalized);
      }
    }

    safeCacheSet(ctx, cacheKey, albums, TTL_ARTIST_LIST_SEC);
  }

  if (opts.recordType) {
    const wanted = String(opts.recordType).toLowerCase();
    return albums.filter(function (a) {
      return a.recordType && a.recordType.toLowerCase() === wanted;
    });
  }

  return albums;
}

module.exports = {
  DEEZER_BASE: DEEZER_BASE,
  stripDiacritics: stripDiacritics,
  stripFeat: stripFeat,
  stripEditionTags: stripEditionTags,
  normalizeText: normalizeText,
  normalizeTitle: normalizeTitle,
  normalizeArtist: normalizeArtist,
  tokenSimilarity: tokenSimilarity,
  scoreTrackMatch: scoreTrackMatch,
  scoreAlbumMatch: scoreAlbumMatch,
  searchTrack: searchTrack,
  searchAlbum: searchAlbum,
  searchArtist: searchArtist,
  getAlbumTracks: getAlbumTracks,
  getTrackById: getTrackById,
  resolveTrackIsrc: resolveTrackIsrc,
  enrichTracksWithIsrc: enrichTracksWithIsrc,
  getArtistTopTracks: getArtistTopTracks,
  getArtistAlbums: getArtistAlbums,
};
