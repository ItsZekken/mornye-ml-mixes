'use strict';

/**
 * Synchronous ListenBrainz & ListenBrainz Labs data provider.
 *
 * Compatible with Mornye's synchronous Rust QuickJS runtime (ES2020, strictly
 * synchronous execution, zero npm dependencies) and offline unit test mocks.
 */

const API_BASE = 'https://api.listenbrainz.org';
const LABS_BASE = 'https://labs.api.listenbrainz.org';
const USER_AGENT = 'MornyeMLMixes/0.1.0 (https://github.com/ItsZekken/mornye-ml-mixes)';

const DEFAULT_SIMILAR_ALGORITHM =
  'session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_true';

const TTL_LISTENS_SEC = 600; // 10 minutes
const TTL_STATS_SEC = 3600; // 1 hour
const TTL_CF_SEC = 3600; // 1 hour
const TTL_SIMILAR_SEC = 7 * 86400; // 7 days
const TTL_NEGATIVE_SEC = 300; // 5 minutes

const VALID_RANGES = new Set([
  'this_week',
  'this_month',
  'this_year',
  'week',
  'month',
  'quarter',
  'half_yearly',
  'year',
  'all_time',
]);

const DEFAULT_HEADERS = {
  Accept: 'application/json',
  'User-Agent': USER_AGENT,
};

function safeLog(ctx, level, message) {
  try {
    if (ctx && ctx.log && typeof ctx.log[level] === 'function') {
      ctx.log[level]('[listenbrainz] ' + message);
    }
  } catch (_) {
    // Never allow logging failures to propagate.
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
    if (parsed && typeof parsed === 'object' && parsed.__lbCache === 1) {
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
    ctx.cacheSet(key, { __lbCache: 1, v: value }, ttl);
  } catch (err) {
    safeLog(ctx, 'warn', 'cacheSet failed for ' + key + ': ' + String(err && err.message ? err.message : err));
  }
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

function httpGetJson(ctx, url, options) {
  const opts = options || {};
  const maxRetries = Number.isFinite(opts.maxRetries) ? opts.maxRetries : 1;
  const headers = Object.assign({}, DEFAULT_HEADERS, opts.headers || {});

  if (!ctx || typeof ctx.httpGet !== 'function') {
    safeLog(ctx, 'error', 'ctx.httpGet is not available');
    return { status: 0, ok: false, data: null, error: 'Missing httpGet in ctx' };
  }

  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    let res = null;
    try {
      res = ctx.httpGet(url, headers);
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      safeLog(ctx, 'warn', 'HTTP error on ' + url + ': ' + msg);
      if (attempt < maxRetries) {
        safeSleep(ctx, 500 * (attempt + 1));
        continue;
      }
      return { status: 0, ok: false, data: null, error: msg };
    }

    if (!res || typeof res !== 'object') {
      safeLog(ctx, 'warn', 'Null/invalid HTTP response for ' + url);
      return { status: 0, ok: false, data: null, error: 'Invalid HTTP response' };
    }

    const status = Number.isFinite(res.status)
      ? res.status
      : (Number.isFinite(res.statusCode) ? res.statusCode : 0);

    // Polite ListenBrainz rate-limit header handling
    const remainingHeader = getHeaderCaseInsensitive(res.headers, 'x-ratelimit-remaining');
    const resetInHeader = getHeaderCaseInsensitive(res.headers, 'x-ratelimit-reset-in');
    if (remainingHeader !== null && Number(remainingHeader) === 0 && resetInHeader !== null) {
      const waitSec = Number(resetInHeader);
      if (Number.isFinite(waitSec) && waitSec > 0 && waitSec <= 5) {
        safeSleep(ctx, Math.ceil(waitSec * 1000));
      }
    }

    if (status === 204) {
      return { status: 204, ok: true, data: null, error: null };
    }

    if (status === 429 || (status >= 500 && status <= 599)) {
      const retryAfter = getHeaderCaseInsensitive(res.headers, 'retry-after');
      const retrySec = retryAfter !== null ? Number(retryAfter) : NaN;
      const backoffMs = Number.isFinite(retrySec) && retrySec > 0
        ? Math.min(retrySec * 1000, 3000)
        : 600 * (attempt + 1);
      safeLog(ctx, 'warn', 'HTTP ' + status + ' on ' + url + (attempt < maxRetries ? ', retrying' : ''));
      if (attempt < maxRetries) {
        safeSleep(ctx, backoffMs);
        continue;
      }
      return { status: status, ok: false, data: null, error: 'HTTP ' + status };
    }

    if (status < 200 || status >= 300) {
      const parsedErr = parseJsonResponse(res);
      const errDetail =
        parsedErr.data && typeof parsedErr.data === 'object' && parsedErr.data.error
          ? String(parsedErr.data.error)
          : ('HTTP ' + status);
      return { status: status, ok: false, data: parsedErr.data, error: errDetail };
    }

    const parsed = parseJsonResponse(res);
    if (!parsed.ok) {
      safeLog(ctx, 'warn', 'Malformed JSON from ' + url + ': ' + parsed.parseError);
      return { status: status, ok: false, data: null, error: 'Malformed JSON: ' + parsed.parseError };
    }

    return { status: status, ok: true, data: parsed.data, error: null };
  }

  return { status: 0, ok: false, data: null, error: 'Request failed' };
}

function cleanString(value) {
  if (typeof value !== 'string') {
    return '';
  }
  return value.trim();
}

function cleanMbid(value) {
  if (typeof value !== 'string') {
    return null;
  }
  const s = value.trim().toLowerCase();
  if (!s) {
    return null;
  }
  return s;
}

function normalizeMbidArray(values) {
  const out = [];
  const seen = new Set();

  function addOne(val) {
    const cleaned = cleanMbid(val);
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }

  if (Array.isArray(values)) {
    for (let i = 0; i < values.length; i += 1) {
      const entry = values[i];
      if (typeof entry === 'string') {
        addOne(entry);
      } else if (entry && typeof entry === 'object' && typeof entry.artist_mbid === 'string') {
        addOne(entry.artist_mbid);
      }
    }
  } else if (typeof values === 'string') {
    addOne(values);
  }

  return out;
}

/**
 * Normalizes a raw ListenBrainz listen object into a clean flat record.
 *
 * @param {object} raw
 * @returns {object|null}
 */
function normalizeListen(raw) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const meta = raw.track_metadata && typeof raw.track_metadata === 'object'
    ? raw.track_metadata
    : {};
  const mapping = meta.mbid_mapping && typeof meta.mbid_mapping === 'object'
    ? meta.mbid_mapping
    : {};
  const additional = meta.additional_info && typeof meta.additional_info === 'object'
    ? meta.additional_info
    : {};

  const trackName = cleanString(meta.track_name || mapping.recording_name || raw.track_name || '');
  const artistName = cleanString(meta.artist_name || raw.artist_name || '');
  const releaseName = cleanString(meta.release_name || raw.release_name || '');

  if (!trackName && !artistName) {
    return null;
  }

  const recordingMbid = cleanMbid(
    mapping.recording_mbid ||
    additional.recording_mbid ||
    raw.recording_mbid ||
    null
  );

  const artistMbids = normalizeMbidArray([].concat(
    Array.isArray(mapping.artist_mbids) ? mapping.artist_mbids : [],
    Array.isArray(mapping.artists) ? mapping.artists : [],
    Array.isArray(additional.artist_mbids) ? additional.artist_mbids : (additional.artist_mbids ? [additional.artist_mbids] : []),
    additional.artist_mbid ? [additional.artist_mbid] : []
  ));

  const releaseMbid = cleanMbid(
    mapping.release_mbid ||
    additional.release_mbid ||
    mapping.caa_release_mbid ||
    raw.release_mbid ||
    null
  );

  const releaseGroupMbid = cleanMbid(
    mapping.release_group_mbid ||
    additional.release_group_mbid ||
    raw.release_group_mbid ||
    null
  );

  const tsNum = Number(raw.listened_at);
  const listenedAt = Number.isFinite(tsNum) && tsNum >= 0 ? Math.floor(tsNum) : 0;

  return {
    trackName: trackName,
    artistName: artistName,
    releaseName: releaseName,
    recordingMbid: recordingMbid,
    artistMbids: artistMbids,
    releaseMbid: releaseMbid,
    releaseGroupMbid: releaseGroupMbid,
    listenedAt: listenedAt,
  };
}

/**
 * Verifies that a ListenBrainz user exists and has listens.
 * Queries `/1/user/{user}/listen-count` and fetches a small sample of recent listens.
 *
 * @param {object} ctx
 * @param {string} username
 * @returns {{ valid: boolean, exists: boolean, username: string, listenCount: number, hasListens: boolean, sampleListens: Array, error: string|null }}
 */
function validateUser(ctx, username) {
  const cleanUser = cleanString(username);
  if (!cleanUser) {
    return {
      valid: false,
      exists: false,
      username: '',
      listenCount: 0,
      hasListens: false,
      sampleListens: [],
      error: 'Username is required',
    };
  }

  const encoded = encodeURIComponent(cleanUser);
  const countUrl = API_BASE + '/1/user/' + encoded + '/listen-count';
  const countRes = httpGetJson(ctx, countUrl, { maxRetries: 1 });

  if (countRes.status === 404) {
    return {
      valid: false,
      exists: false,
      username: cleanUser,
      listenCount: 0,
      hasListens: false,
      sampleListens: [],
      error: 'ListenBrainz user not found: ' + cleanUser,
    };
  }

  if (!countRes.ok) {
    return {
      valid: false,
      exists: false,
      username: cleanUser,
      listenCount: 0,
      hasListens: false,
      sampleListens: [],
      error: countRes.error || 'Failed to validate ListenBrainz user',
    };
  }

  const rawCount =
    countRes.data &&
    countRes.data.payload &&
    Number.isFinite(Number(countRes.data.payload.count))
      ? Number(countRes.data.payload.count)
      : 0;

  // Fetch a small sample of listens to confirm endpoint access and recent history.
  const sampleUrl = API_BASE + '/1/user/' + encoded + '/listens?count=5';
  const sampleRes = httpGetJson(ctx, sampleUrl, { maxRetries: 1 });
  const sampleListens = [];
  if (sampleRes.ok && sampleRes.data && sampleRes.data.payload && Array.isArray(sampleRes.data.payload.listens)) {
    const rawListens = sampleRes.data.payload.listens;
    for (let i = 0; i < rawListens.length; i += 1) {
      const normalized = normalizeListen(rawListens[i]);
      if (normalized) {
        sampleListens.push(normalized);
      }
    }
  }

  const hasListens = rawCount > 0 || sampleListens.length > 0;
  return {
    valid: hasListens,
    exists: true,
    username: cleanUser,
    listenCount: Math.max(rawCount, sampleListens.length),
    hasListens: hasListens,
    sampleListens: sampleListens,
    error: hasListens ? null : 'User exists but has no listens yet',
  };
}

/**
 * Fetches and paginates recent listens for a user up to `limit` using `max_ts`.
 *
 * @param {object} ctx
 * @param {string} username
 * @param {number} [limit=500]
 * @param {object} [options]
 * @returns {Array<object>}
 */
function fetchListens(ctx, username, limit, options) {
  const cleanUser = cleanString(username);
  if (!cleanUser) {
    safeLog(ctx, 'warn', 'fetchListens called with empty username');
    return [];
  }

  const opts = options || {};
  const parsedLimit = Number(limit);
  const targetLimit = Number.isFinite(parsedLimit) && parsedLimit > 0
    ? Math.min(Math.floor(parsedLimit), 2000)
    : 500;

  const cacheTtl = Number.isFinite(opts.cacheTtlSec) ? opts.cacheTtlSec : TTL_LISTENS_SEC;
  const cacheKey = 'lb:listens:' + cleanUser.toLowerCase() + ':' + targetLimit;

  if (!opts.bypassCache && cacheTtl > 0) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      return cached.value;
    }
  }

  const encoded = encodeURIComponent(cleanUser);
  const results = [];
  const seenKeys = new Set();
  let maxTs = Number.isFinite(opts.maxTs) ? Math.floor(opts.maxTs) : null;
  const maxPages = Math.min(Math.ceil(targetLimit / 100) + 2, 25);

  for (let page = 0; page < maxPages && results.length < targetLimit; page += 1) {
    const remaining = targetLimit - results.length;
    const count = Math.min(100, remaining);
    let url = API_BASE + '/1/user/' + encoded + '/listens?count=' + count;
    if (maxTs !== null) {
      url += '&max_ts=' + maxTs;
    }

    const res = httpGetJson(ctx, url, { maxRetries: 1 });
    if (!res.ok || res.status === 204 || !res.data || !res.data.payload) {
      if (res.status !== 204 && !res.ok) {
        safeLog(ctx, 'warn', 'fetchListens stopped on page ' + page + ': ' + (res.error || 'unknown error'));
      }
      break;
    }

    const rawListens = Array.isArray(res.data.payload.listens) ? res.data.payload.listens : [];
    if (rawListens.length === 0) {
      break;
    }

    let oldestTsInPage = null;
    for (let i = 0; i < rawListens.length; i += 1) {
      const item = rawListens[i];
      const rawTs = Number(item && item.listened_at);
      if (Number.isFinite(rawTs) && rawTs > 0) {
        if (oldestTsInPage === null || rawTs < oldestTsInPage) {
          oldestTsInPage = Math.floor(rawTs);
        }
      }

      const normalized = normalizeListen(item);
      if (!normalized) {
        continue;
      }

      const dedupKey =
        String(normalized.listenedAt) + '|' +
        (normalized.recordingMbid || normalized.trackName.toLowerCase()) + '|' +
        normalized.artistName.toLowerCase();

      if (!seenKeys.has(dedupKey)) {
        seenKeys.add(dedupKey);
        results.push(normalized);
        if (results.length >= targetLimit) {
          break;
        }
      }
    }

    if (rawListens.length < count) {
      break;
    }
    if (oldestTsInPage === null) {
      break;
    }
    if (maxTs !== null && oldestTsInPage >= maxTs) {
      break;
    }
    maxTs = oldestTsInPage;
  }

  if (results.length > 0 && cacheTtl > 0) {
    safeCacheSet(ctx, cacheKey, results, cacheTtl);
  }
  return results;
}

/**
 * Fetches top artists stats for a ListenBrainz user.
 * Handles HTTP 204 No Content and 404 gracefully by returning `[]`.
 *
 * @param {object} ctx
 * @param {string} username
 * @param {string} [range='all_time']
 * @param {object} [options]
 * @returns {Array<object>}
 */
function fetchTopArtists(ctx, username, range, options) {
  const cleanUser = cleanString(username);
  if (!cleanUser) {
    return [];
  }

  const opts = options || {};
  const safeRange = VALID_RANGES.has(range) ? range : 'all_time';
  const parsedCount = Number(opts.count);
  const count = Number.isFinite(parsedCount) && parsedCount > 0 ? Math.min(Math.floor(parsedCount), 100) : 100;
  const cacheTtl = Number.isFinite(opts.cacheTtlSec) ? opts.cacheTtlSec : TTL_STATS_SEC;
  const cacheKey = 'lb:top_artists:' + cleanUser.toLowerCase() + ':' + safeRange + ':' + count;

  if (!opts.bypassCache && cacheTtl > 0) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      return cached.value;
    }
  }

  const url =
    API_BASE +
    '/1/stats/user/' +
    encodeURIComponent(cleanUser) +
    '/artists?range=' +
    encodeURIComponent(safeRange) +
    '&count=' +
    count;

  const res = httpGetJson(ctx, url, { maxRetries: 1 });
  if (res.status === 204 || res.status === 404) {
    return [];
  }
  if (!res.ok || !res.data || !res.data.payload || !Array.isArray(res.data.payload.artists)) {
    if (!res.ok) {
      safeLog(ctx, 'warn', 'fetchTopArtists failed for ' + cleanUser + ' (' + safeRange + '): ' + (res.error || 'unknown'));
    }
    return [];
  }

  const out = [];
  const artists = res.data.payload.artists;
  for (let i = 0; i < artists.length; i += 1) {
    const item = artists[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const artistName = cleanString(item.artist_name || item.name || '');
    if (!artistName) {
      continue;
    }
    const artistMbids = normalizeMbidArray([].concat(
      item.artist_mbid ? [item.artist_mbid] : [],
      Array.isArray(item.artist_mbids) ? item.artist_mbids : []
    ));
    const listenCount = Number.isFinite(Number(item.listen_count)) ? Number(item.listen_count) : 0;

    out.push({
      artistName: artistName,
      artistMbid: artistMbids.length > 0 ? artistMbids[0] : null,
      artistMbids: artistMbids,
      listenCount: listenCount,
      range: safeRange,
    });
  }

  if (cacheTtl > 0) {
    safeCacheSet(ctx, cacheKey, out, cacheTtl);
  }
  return out;
}

/**
 * Fetches top release-groups stats for a ListenBrainz user.
 * Handles HTTP 204 No Content and 404 gracefully by returning `[]`.
 *
 * @param {object} ctx
 * @param {string} username
 * @param {string} [range='all_time']
 * @param {object} [options]
 * @returns {Array<object>}
 */
function fetchTopReleaseGroups(ctx, username, range, options) {
  const cleanUser = cleanString(username);
  if (!cleanUser) {
    return [];
  }

  const opts = options || {};
  const safeRange = VALID_RANGES.has(range) ? range : 'all_time';
  const parsedCount = Number(opts.count);
  const count = Number.isFinite(parsedCount) && parsedCount > 0 ? Math.min(Math.floor(parsedCount), 100) : 100;
  const cacheTtl = Number.isFinite(opts.cacheTtlSec) ? opts.cacheTtlSec : TTL_STATS_SEC;
  const cacheKey = 'lb:top_rgs:' + cleanUser.toLowerCase() + ':' + safeRange + ':' + count;

  if (!opts.bypassCache && cacheTtl > 0) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      return cached.value;
    }
  }

  const url =
    API_BASE +
    '/1/stats/user/' +
    encodeURIComponent(cleanUser) +
    '/release-groups?range=' +
    encodeURIComponent(safeRange) +
    '&count=' +
    count;

  const res = httpGetJson(ctx, url, { maxRetries: 1 });
  if (res.status === 204 || res.status === 404) {
    return [];
  }
  if (!res.ok || !res.data || !res.data.payload || !Array.isArray(res.data.payload.release_groups)) {
    if (!res.ok) {
      safeLog(ctx, 'warn', 'fetchTopReleaseGroups failed for ' + cleanUser + ' (' + safeRange + '): ' + (res.error || 'unknown'));
    }
    return [];
  }

  const out = [];
  const rgs = res.data.payload.release_groups;
  for (let i = 0; i < rgs.length; i += 1) {
    const item = rgs[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const releaseGroupName = cleanString(item.release_group_name || item.release_name || item.title || '');
    const artistName = cleanString(item.artist_name || '');
    if (!releaseGroupName && !item.release_group_mbid) {
      continue;
    }
    const artistMbids = normalizeMbidArray([].concat(
      Array.isArray(item.artist_mbids) ? item.artist_mbids : [],
      item.artist_mbid ? [item.artist_mbid] : []
    ));
    const listenCount = Number.isFinite(Number(item.listen_count)) ? Number(item.listen_count) : 0;

    out.push({
      releaseGroupName: releaseGroupName,
      releaseGroupMbid: cleanMbid(item.release_group_mbid),
      artistName: artistName,
      artistMbids: artistMbids,
      listenCount: listenCount,
      caaId: item.caa_id !== undefined && item.caa_id !== null ? item.caa_id : null,
      caaReleaseMbid: cleanMbid(item.caa_release_mbid),
      range: safeRange,
    });
  }

  if (cacheTtl > 0) {
    safeCacheSet(ctx, cacheKey, out, cacheTtl);
  }
  return out;
}

/**
 * Fetches collaborative-filtering recording recommendations for a ListenBrainz user.
 * Handles HTTP 204 No Content, 404, and empty payloads cleanly by returning `[]`.
 *
 * @param {object} ctx
 * @param {string} username
 * @param {number} [count=100]
 * @param {object} [options]
 * @returns {Array<object>}
 */
function fetchCfRecommendations(ctx, username, count, options) {
  const cleanUser = cleanString(username);
  if (!cleanUser) {
    return [];
  }

  const opts = options || {};
  const parsedCount = Number(count);
  const safeCount = Number.isFinite(parsedCount) && parsedCount > 0
    ? Math.min(Math.floor(parsedCount), 1000)
    : 100;
  const cacheTtl = Number.isFinite(opts.cacheTtlSec) ? opts.cacheTtlSec : TTL_CF_SEC;
  const cacheKey = 'lb:cf_recs:' + cleanUser.toLowerCase() + ':' + safeCount;

  if (!opts.bypassCache && cacheTtl > 0) {
    const cached = safeCacheGet(ctx, cacheKey);
    if (cached.hit && Array.isArray(cached.value)) {
      return cached.value;
    }
  }

  const url =
    API_BASE +
    '/1/cf/recommendation/user/' +
    encodeURIComponent(cleanUser) +
    '/recording?count=' +
    safeCount;

  const res = httpGetJson(ctx, url, { maxRetries: 1 });
  if (res.status === 204 || res.status === 404) {
    return [];
  }
  if (!res.ok || !res.data || !res.data.payload) {
    if (!res.ok) {
      safeLog(ctx, 'warn', 'fetchCfRecommendations failed for ' + cleanUser + ': ' + (res.error || 'unknown'));
    }
    return [];
  }

  const rawItems = Array.isArray(res.data.payload.mbids) ? res.data.payload.mbids : [];
  if (rawItems.length === 0) {
    return [];
  }

  let minRaw = Infinity;
  let maxRaw = -Infinity;
  const validRows = [];

  for (let i = 0; i < rawItems.length; i += 1) {
    const item = rawItems[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const recordingMbid = cleanMbid(item.recording_mbid || item.mbid);
    if (!recordingMbid) {
      continue;
    }
    const rawScore = Number.isFinite(Number(item.score)) ? Number(item.score) : 0;
    if (rawScore < minRaw) {
      minRaw = rawScore;
    }
    if (rawScore > maxRaw) {
      maxRaw = rawScore;
    }
    validRows.push({ item: item, recordingMbid: recordingMbid, rawScore: rawScore });
  }

  const needsRescale = minRaw < 0 || maxRaw > 1;
  const span = maxRaw - minRaw;
  const out = [];

  for (let i = 0; i < validRows.length; i += 1) {
    const row = validRows[i];
    const item = row.item;
    let normalizedScore = row.rawScore;
    if (needsRescale) {
      normalizedScore = span > 0 ? (row.rawScore - minRaw) / span : 1;
    }
    normalizedScore = Math.max(0, Math.min(1, normalizedScore));

    out.push({
      recordingMbid: row.recordingMbid,
      score: normalizedScore,
      rawScore: row.rawScore,
      latestListenedAt: Number.isFinite(Number(item.latest_listened_at))
        ? Number(item.latest_listened_at)
        : null,
      trackName: cleanString(item.recording_name || item.track_name || '') || null,
      artistName: cleanString(item.artist_name || '') || null,
      artistMbids: normalizeMbidArray(item.artist_mbids || item.artist_mbid || []),
      releaseName: cleanString(item.release_name || '') || null,
      releaseGroupMbid: cleanMbid(item.release_group_mbid),
    });
  }

  out.sort(function (a, b) {
    return b.score - a.score;
  });

  if (cacheTtl > 0) {
    safeCacheSet(ctx, cacheKey, out, cacheTtl);
  }
  return out;
}

function extractLabsRows(data) {
  if (Array.isArray(data)) {
    return data;
  }
  if (data && typeof data === 'object') {
    if (Array.isArray(data.data)) {
      return data.data;
    }
    if (Array.isArray(data.payload)) {
      return data.payload;
    }
    if (Array.isArray(data.results)) {
      return data.results;
    }
  }
  return [];
}

function querySimilarArtistsRaw(ctx, mbids, algorithm) {
  const params = [];
  for (let i = 0; i < mbids.length; i += 1) {
    params.push('artist_mbids=' + encodeURIComponent(mbids[i]));
  }
  params.push('algorithm=' + encodeURIComponent(algorithm));
  const url = LABS_BASE + '/similar-artists/json?' + params.join('&');
  return httpGetJson(ctx, url, { maxRetries: 1 });
}

/**
 * Queries ListenBrainz Labs similar-artists endpoint for one or more seed artist MBIDs.
 * Supports batch or per-MBID GET queries, caches results per seed MBID, and degrades
 * gracefully to `[]` if Labs returns non-200 or empty data.
 *
 * @param {object} ctx
 * @param {string|Array<string>} artistMbids
 * @param {object} [options]
 * @returns {Array<object>}
 */
function fetchSimilarArtists(ctx, artistMbids, options) {
  const opts = options || {};
  const seeds = normalizeMbidArray(artistMbids);
  if (seeds.length === 0) {
    return [];
  }

  const algorithm = cleanString(opts.algorithm) || DEFAULT_SIMILAR_ALGORITHM;
  const maxSeeds = Number.isFinite(opts.maxSeedArtists) && opts.maxSeedArtists > 0
    ? Math.floor(opts.maxSeedArtists)
    : 15;
  const limit = Number.isFinite(opts.limit) && opts.limit > 0
    ? Math.floor(opts.limit)
    : 50;
  const batchEnabled = opts.batch !== false;
  const batchSize = Number.isFinite(opts.batchSize) && opts.batchSize > 0
    ? Math.min(Math.floor(opts.batchSize), 10)
    : 5;
  const includeSeeds = Boolean(opts.includeSeeds);
  const cacheTtl = Number.isFinite(opts.cacheTtlSec) ? opts.cacheTtlSec : TTL_SIMILAR_SEC;

  const selectedSeeds = seeds.slice(0, maxSeeds);
  const seedSet = new Set(selectedSeeds);
  const perSeedRows = new Map();
  const uncachedSeeds = [];

  for (let i = 0; i < selectedSeeds.length; i += 1) {
    const mbid = selectedSeeds[i];
    const cacheKey = 'lb:similar:' + mbid + ':' + algorithm;
    if (!opts.bypassCache && cacheTtl > 0) {
      const cached = safeCacheGet(ctx, cacheKey);
      if (cached.hit && Array.isArray(cached.value)) {
        perSeedRows.set(mbid, cached.value);
        continue;
      }
    }
    uncachedSeeds.push(mbid);
  }

  function storeSeedRows(mbid, rows, isNegative) {
    perSeedRows.set(mbid, rows);
    if (cacheTtl > 0) {
      const cacheKey = 'lb:similar:' + mbid + ':' + algorithm;
      safeCacheSet(ctx, cacheKey, rows, isNegative ? TTL_NEGATIVE_SEC : cacheTtl);
    }
  }

  function normalizeRow(row, fallbackRefMbid) {
    if (!row || typeof row !== 'object') {
      return null;
    }
    const artistMbid = cleanMbid(row.artist_mbid || row.mbid);
    const artistName = cleanString(row.name || row.artist_name || '');
    if (!artistMbid && !artistName) {
      return null;
    }
    const rawScore = Number.isFinite(Number(row.score)) ? Number(row.score) : 0;
    const referenceMbid = cleanMbid(row.reference_mbid || row.seed_mbid || fallbackRefMbid);
    return {
      artistMbid: artistMbid,
      artistName: artistName,
      rawScore: rawScore,
      type: cleanString(row.type || '') || null,
      comment: cleanString(row.comment || ''),
      referenceMbid: referenceMbid,
    };
  }

  if (uncachedSeeds.length > 0) {
    const effectiveBatchSize = batchEnabled ? batchSize : 1;
    for (let start = 0; start < uncachedSeeds.length; start += effectiveBatchSize) {
      const chunk = uncachedSeeds.slice(start, start + effectiveBatchSize);
      const res = querySimilarArtistsRaw(ctx, chunk, algorithm);

      if (res.ok && res.status !== 204) {
        const rawRows = extractLabsRows(res.data);
        const grouped = new Map();
        for (let c = 0; c < chunk.length; c += 1) {
          grouped.set(chunk[c], []);
        }

        for (let r = 0; r < rawRows.length; r += 1) {
          const normalized = normalizeRow(rawRows[r], chunk.length === 1 ? chunk[0] : null);
          if (!normalized) {
            continue;
          }
          if (normalized.referenceMbid && grouped.has(normalized.referenceMbid)) {
            grouped.get(normalized.referenceMbid).push(normalized);
          } else {
            // If Labs omitted reference_mbid, attach to the first seed in this chunk.
            grouped.get(chunk[0]).push(normalized);
          }
        }

        for (let c = 0; c < chunk.length; c += 1) {
          const seed = chunk[c];
          const rows = grouped.get(seed) || [];
          storeSeedRows(seed, rows, rows.length === 0);
        }
      } else if (chunk.length > 1 && res.status >= 400 && res.status < 500) {
        // Fallback to per-MBID GET if a batched query was rejected with 4xx.
        safeLog(ctx, 'warn', 'Labs similar-artists batch rejected with HTTP ' + res.status + ', falling back to per-MBID');
        for (let c = 0; c < chunk.length; c += 1) {
          const singleMbid = chunk[c];
          const singleRes = querySimilarArtistsRaw(ctx, [singleMbid], algorithm);
          if (singleRes.ok && singleRes.status !== 204) {
            const rawRows = extractLabsRows(singleRes.data);
            const list = [];
            for (let r = 0; r < rawRows.length; r += 1) {
              const normalized = normalizeRow(rawRows[r], singleMbid);
              if (normalized) {
                list.push(normalized);
              }
            }
            storeSeedRows(singleMbid, list, list.length === 0);
          } else {
            storeSeedRows(singleMbid, [], true);
          }
        }
      } else {
        safeLog(ctx, 'warn', 'Labs similar-artists request failed: ' + (res.error || ('HTTP ' + res.status)));
        for (let c = 0; c < chunk.length; c += 1) {
          perSeedRows.set(chunk[c], []);
        }
      }
    }
  }

  // Aggregate similar artists across all seed MBIDs.
  const aggregated = new Map();
  let maxAggScore = 0;

  for (let i = 0; i < selectedSeeds.length; i += 1) {
    const seed = selectedSeeds[i];
    const rows = perSeedRows.get(seed) || [];
    for (let r = 0; r < rows.length; r += 1) {
      const row = rows[r];
      if (!includeSeeds && row.artistMbid && seedSet.has(row.artistMbid)) {
        continue;
      }
      const key = row.artistMbid || ('name:' + row.artistName.toLowerCase());
      let entry = aggregated.get(key);
      if (!entry) {
        entry = {
          artistMbid: row.artistMbid,
          artistName: row.artistName,
          rawScore: 0,
          type: row.type,
          comment: row.comment,
          referenceMbids: [],
        };
        aggregated.set(key, entry);
      }
      if (!entry.artistName && row.artistName) {
        entry.artistName = row.artistName;
      }
      if (!entry.type && row.type) {
        entry.type = row.type;
      }
      entry.rawScore += Math.max(0, Number(row.rawScore) || 0);
      if (entry.referenceMbids.indexOf(seed) === -1) {
        entry.referenceMbids.push(seed);
      }
      if (entry.rawScore > maxAggScore) {
        maxAggScore = entry.rawScore;
      }
    }
  }

  const out = [];
  aggregated.forEach(function (entry) {
    const score = maxAggScore > 0 ? Math.min(1, entry.rawScore / maxAggScore) : 0;
    out.push({
      artistMbid: entry.artistMbid,
      artistName: entry.artistName,
      score: score,
      rawScore: entry.rawScore,
      type: entry.type,
      comment: entry.comment,
      referenceMbids: entry.referenceMbids,
    });
  });

  out.sort(function (a, b) {
    if (b.rawScore !== a.rawScore) {
      return b.rawScore - a.rawScore;
    }
    return a.artistName.localeCompare(b.artistName);
  });

  return out.slice(0, limit);
}

module.exports = {
  API_BASE: API_BASE,
  LABS_BASE: LABS_BASE,
  DEFAULT_SIMILAR_ALGORITHM: DEFAULT_SIMILAR_ALGORITHM,
  normalizeListen: normalizeListen,
  validateUser: validateUser,
  fetchListens: fetchListens,
  fetchTopArtists: fetchTopArtists,
  fetchTopReleaseGroups: fetchTopReleaseGroups,
  fetchCfRecommendations: fetchCfRecommendations,
  fetchSimilarArtists: fetchSimilarArtists,
};
