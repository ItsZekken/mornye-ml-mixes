'use strict';

/**
 * Synchronous MusicBrainz & Cover Art Archive metadata provider.
 *
 * Compatible with Mornye's synchronous Rust QuickJS runtime (ES2020, strictly
 * synchronous execution, zero npm dependencies) and offline unit test mocks.
 *
 * Enforces an identifiable User-Agent, aggressive long-TTL caching, polite 1 req/s
 * spacing, and a hard per-cycle request/time budget so training finishes well
 * within Mornye's 120s action timeout.
 */

const MB_BASE = 'https://musicbrainz.org/ws/2';
const CAA_BASE = 'https://coverartarchive.org';
const USER_AGENT = 'MornyeMLMixes/0.1.0 (https://github.com/ItsZekken/mornye-ml-mixes)';

const TTL_ENTITY_SEC = 14 * 86400; // 14 days
const TTL_SEARCH_SEC = 7 * 86400; // 7 days
const TTL_NEGATIVE_SEC = 86400; // 1 day

const DEFAULT_MAX_REQUESTS = 25;
const DEFAULT_MIN_INTERVAL_MS = 1050; // MusicBrainz asks for <= 1 req/sec
const DEFAULT_MAX_ELAPSED_MS = 45000; // Stay well within 120s Mornye timeout

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const DEFAULT_HEADERS = {
  Accept: 'application/json',
  'User-Agent': USER_AGENT,
};

// Per-ctx default budget store so isolated train cycles & unit tests do not interfere.
const ctxBudgets = new WeakMap();

function safeLog(ctx, level, message) {
  try {
    if (ctx && ctx.log && typeof ctx.log[level] === 'function') {
      ctx.log[level]('[musicbrainz] ' + message);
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
    if (parsed && typeof parsed === 'object' && parsed.__mbCache === 1) {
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
    ctx.cacheSet(key, { __mbCache: 1, v: value }, ttl);
  } catch (err) {
    safeLog(ctx, 'warn', 'cacheSet failed for ' + key + ': ' + String(err && err.message ? err.message : err));
  }
}

/**
 * Creates a request budget & polite rate-limit tracker for a train cycle.
 *
 * @param {object} [options]
 * @returns {object}
 */
function createRequestBudget(options) {
  const opts = options || {};
  const maxRequests = Number.isFinite(opts.maxRequests) && opts.maxRequests >= 0
    ? Math.floor(opts.maxRequests)
    : DEFAULT_MAX_REQUESTS;
  const minIntervalMs = Number.isFinite(opts.minIntervalMs) && opts.minIntervalMs >= 0
    ? Math.floor(opts.minIntervalMs)
    : DEFAULT_MIN_INTERVAL_MS;
  const maxElapsedMs = Number.isFinite(opts.maxElapsedMs) && opts.maxElapsedMs > 0
    ? Math.floor(opts.maxElapsedMs)
    : DEFAULT_MAX_ELAPSED_MS;

  return {
    maxRequests: maxRequests,
    minIntervalMs: minIntervalMs,
    maxElapsedMs: maxElapsedMs,
    used: 0,
    startedAt: Date.now(),
    lastRequestAt: 0,
    exhaustedLogged: false,
    rateLimitedCount: 0,
  };
}

function getOrCreateBudget(ctx, options) {
  if (options && options.budget && typeof options.budget === 'object') {
    return options.budget;
  }
  if (ctx && typeof ctx === 'object') {
    if (ctx.mbBudget && typeof ctx.mbBudget === 'object') {
      return ctx.mbBudget;
    }
    let existing = ctxBudgets.get(ctx);
    if (!existing) {
      existing = createRequestBudget(options);
      ctxBudgets.set(ctx, existing);
    }
    return existing;
  }
  return createRequestBudget(options);
}

function canSpendBudget(ctx, budget) {
  const now = Date.now();
  const elapsed = now - budget.startedAt;
  if (budget.used >= budget.maxRequests) {
    if (!budget.exhaustedLogged) {
      budget.exhaustedLogged = true;
      safeLog(ctx, 'info', 'Request budget exhausted (' + budget.used + '/' + budget.maxRequests + ' requests); skipping further MusicBrainz HTTP lookups');
    }
    return false;
  }
  if (elapsed >= budget.maxElapsedMs) {
    if (!budget.exhaustedLogged) {
      budget.exhaustedLogged = true;
      safeLog(ctx, 'info', 'Time budget exhausted (' + elapsed + 'ms/' + budget.maxElapsedMs + 'ms); skipping further MusicBrainz HTTP lookups');
    }
    return false;
  }
  if (budget.rateLimitedCount >= 3) {
    if (!budget.exhaustedLogged) {
      budget.exhaustedLogged = true;
      safeLog(ctx, 'warn', 'MusicBrainz repeatedly rate-limited; halting further lookups for this cycle');
    }
    return false;
  }
  return true;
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

function mbHttpGet(ctx, url, options) {
  if (!ctx || typeof ctx.httpGet !== 'function') {
    safeLog(ctx, 'error', 'ctx.httpGet is not available');
    return { status: 0, ok: false, data: null, budgetExhausted: false, error: 'Missing httpGet in ctx' };
  }

  const opts = options || {};
  const budget = getOrCreateBudget(ctx, opts);

  if (!canSpendBudget(ctx, budget)) {
    return { status: 0, ok: false, data: null, budgetExhausted: true, error: 'Budget exhausted' };
  }

  // Enforce polite >= 1 req/s interval when ctx.sleep is available.
  if (budget.lastRequestAt > 0 && budget.minIntervalMs > 0) {
    const sinceLast = Date.now() - budget.lastRequestAt;
    if (sinceLast < budget.minIntervalMs) {
      safeSleep(ctx, budget.minIntervalMs - sinceLast);
    }
  }

  budget.used += 1;
  budget.lastRequestAt = Date.now();

  let res = null;
  try {
    res = ctx.httpGet(url, DEFAULT_HEADERS);
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    safeLog(ctx, 'warn', 'HTTP error on ' + url + ': ' + msg);
    return { status: 0, ok: false, data: null, budgetExhausted: false, error: msg };
  }

  if (!res || typeof res !== 'object') {
    safeLog(ctx, 'warn', 'Invalid HTTP response for ' + url);
    return { status: 0, ok: false, data: null, budgetExhausted: false, error: 'Invalid HTTP response' };
  }

  const status = Number.isFinite(res.status)
    ? res.status
    : (Number.isFinite(res.statusCode) ? res.statusCode : 0);

  if (status === 429 || status === 503) {
    budget.rateLimitedCount += 1;
    const retryAfter = getHeaderCaseInsensitive(res.headers, 'retry-after');
    const retrySec = retryAfter !== null ? Number(retryAfter) : NaN;
    const backoffMs = Number.isFinite(retrySec) && retrySec > 0
      ? Math.min(retrySec * 1000, 2500)
      : 1500;
    safeLog(ctx, 'warn', 'MusicBrainz rate-limited (HTTP ' + status + ') on ' + url);
    safeSleep(ctx, backoffMs);
    return { status: status, ok: false, data: null, budgetExhausted: false, error: 'HTTP ' + status };
  }

  if (status === 204 || status === 404) {
    return { status: status, ok: false, data: null, budgetExhausted: false, error: 'HTTP ' + status };
  }

  if (status < 200 || status >= 300) {
    safeLog(ctx, 'warn', 'MusicBrainz HTTP ' + status + ' on ' + url);
    return { status: status, ok: false, data: null, budgetExhausted: false, error: 'HTTP ' + status };
  }

  const parsed = parseJsonResponse(res);
  if (!parsed.ok) {
    safeLog(ctx, 'warn', 'Malformed JSON from ' + url + ': ' + parsed.parseError);
    return { status: status, ok: false, data: null, budgetExhausted: false, error: parsed.parseError };
  }

  return { status: status, ok: true, data: parsed.data, budgetExhausted: false, error: null };
}

function cleanString(value) {
  if (typeof value !== 'string') {
    return '';
  }
  return value.trim();
}

function isValidMbid(value) {
  return typeof value === 'string' && UUID_RE.test(value.trim());
}

function cleanMbid(value) {
  if (typeof value !== 'string') {
    return null;
  }
  const trimmed = value.trim().toLowerCase();
  return UUID_RE.test(trimmed) ? trimmed : null;
}

function normalizeForCompare(str) {
  return String(str || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .normalize('NFC')
    .toLowerCase()
    .replace(/&/g, ' and ')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function escapeLucenePhrase(str) {
  return cleanString(str).replace(/([\\"])/g, '\\$1');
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
  return Number.isFinite(year) && year >= 1000 && year <= 2100 ? year : null;
}

function mergeTagsAndGenres(raw) {
  const byName = new Map();

  function addList(list, defaultWeight, isGenre) {
    if (!Array.isArray(list)) {
      return;
    }
    for (let i = 0; i < list.length; i += 1) {
      const item = list[i];
      if (!item || typeof item !== 'object') {
        continue;
      }
      const name = cleanString(item.name || '').toLowerCase();
      if (!name) {
        continue;
      }
      const rawCount = Number(item.count);
      const count = Number.isFinite(rawCount) ? rawCount : defaultWeight;
      if (count <= 0) {
        continue;
      }
      const existing = byName.get(name);
      if (!existing) {
        byName.set(name, { name: name, count: count, isGenre: Boolean(isGenre) });
      } else {
        byName.set(name, {
          name: name,
          count: Math.max(existing.count, count),
          isGenre: existing.isGenre || Boolean(isGenre),
        });
      }
    }
  }

  addList(raw && raw.genres, 2, true);
  addList(raw && raw.tags, 1, false);

  function sortTagItems(list) {
    list.sort(function (a, b) {
      if (b.count !== a.count) {
        return b.count - a.count;
      }
      if (a.isGenre !== b.isGenre) {
        return a.isGenre ? -1 : 1;
      }
      return a.name.localeCompare(b.name);
    });
    return list;
  }

  const allTags = [];
  const genres = [];
  const userTags = [];

  byName.forEach(function (val) {
    allTags.push(val);
    if (val.isGenre) {
      genres.push(val);
    } else {
      userTags.push(val);
    }
  });

  sortTagItems(allTags);
  sortTagItems(genres);
  sortTagItems(userTags);

  const limitedTags = allTags.slice(0, 25);
  const limitedGenres = genres.slice(0, 20);
  const limitedUserTags = userTags.slice(0, 20);
  const tagNames = [];
  for (let i = 0; i < limitedTags.length; i += 1) {
    tagNames.push(limitedTags[i].name);
  }
  return {
    genres: limitedGenres,
    userTags: limitedUserTags,
    tags: limitedTags,
    tagNames: tagNames,
  };
}

function extractArtistCreditName(artistCredit) {
  if (!Array.isArray(artistCredit) || artistCredit.length === 0) {
    return '';
  }
  let combined = '';
  for (let i = 0; i < artistCredit.length; i += 1) {
    const part = artistCredit[i];
    if (!part) {
      continue;
    }
    if (typeof part === 'string') {
      combined += part;
    } else if (typeof part === 'object') {
      const name = cleanString(part.name || (part.artist && part.artist.name) || '');
      const joinphrase = typeof part.joinphrase === 'string' ? part.joinphrase : '';
      combined += name + joinphrase;
    }
  }
  return combined.trim();
}

function extractArtistCreditMbids(artistCredit) {
  const out = [];
  const seen = new Set();
  if (!Array.isArray(artistCredit)) {
    return out;
  }
  for (let i = 0; i < artistCredit.length; i += 1) {
    const part = artistCredit[i];
    const mbid = cleanMbid(part && part.artist && part.artist.id);
    if (mbid && !seen.has(mbid)) {
      seen.add(mbid);
      out.push(mbid);
    }
  }
  return out;
}

function isTokenBoundarySubstring(shorter, longer) {
  const idx = longer.indexOf(shorter);
  if (idx === -1) {
    return false;
  }
  const beforeOk = idx === 0 || longer.charAt(idx - 1) === ' ';
  const endIdx = idx + shorter.length;
  const afterOk = endIdx === longer.length || longer.charAt(endIdx) === ' ';
  return beforeOk && afterOk;
}

function textMatchScore(a, b) {
  const na = normalizeForCompare(a);
  const nb = normalizeForCompare(b);
  if (!na || !nb) {
    return 0;
  }
  if (na === nb) {
    return 1;
  }
  const tokensA = new Set(na.split(' ').filter(Boolean));
  const tokensB = new Set(nb.split(' ').filter(Boolean));
  let inter = 0;
  tokensA.forEach(function (t) {
    if (tokensB.has(t)) {
      inter += 1;
    }
  });
  const union = tokensA.size + tokensB.size - inter;
  let score = union > 0 ? inter / union : 0;

  const shorter = na.length <= nb.length ? na : nb;
  const longer = na.length <= nb.length ? nb : na;
  if (isTokenBoundarySubstring(shorter, longer)) {
    const lenRatio = shorter.length / longer.length;
    score = Math.max(score, 0.50 + 0.45 * lenRatio);
  }
  return Math.max(0, Math.min(1, score));
}

/**
 * Builds the Cover Art Archive front cover URL for a release-group MBID.
 *
 * @param {string} mbid
 * @param {number|string} [size=500]
 * @returns {string|null}
 */
function getCoverArtUrl(mbid, size) {
  const clean = cleanString(mbid);
  if (!clean) {
    return null;
  }
  const encoded = encodeURIComponent(clean.toLowerCase());
  if (size === 'full') {
    return CAA_BASE + '/release-group/' + encoded + '/front';
  }
  const resolvedSize = size === 250 || size === 500 || size === 1200 || size === '250' || size === '500' || size === '1200'
    ? String(size)
    : '500';
  return CAA_BASE + '/release-group/' + encoded + '/front-' + resolvedSize;
}

function normalizeArtist(raw, fallbackMbid, fallbackName, fromSearch) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const merged = mergeTagsAndGenres(raw);
  const lifeSpan = raw['life-span'] && typeof raw['life-span'] === 'object' ? raw['life-span'] : {};
  const areaObj = raw.area && typeof raw.area === 'object' ? raw.area : null;
  const areaName = areaObj ? cleanString(areaObj.name || '') : '';
  const areaIso = areaObj && Array.isArray(areaObj['iso-3166-1-codes']) && areaObj['iso-3166-1-codes'].length > 0
    ? cleanString(areaObj['iso-3166-1-codes'][0])
    : '';
  const country = cleanString(raw.country || '') || areaIso || areaName || null;
  const area = areaName || cleanString(raw.country || '') || null;

  return {
    mbid: cleanMbid(raw.id) || cleanMbid(fallbackMbid) || null,
    name: cleanString(raw.name || fallbackName || ''),
    sortName: cleanString(raw['sort-name'] || '') || null,
    type: cleanString(raw.type || '') || null,
    country: country,
    area: area,
    beginYear: parseYear(lifeSpan.begin),
    endYear: parseYear(lifeSpan.end),
    ended: Boolean(lifeSpan.ended),
    genres: merged.genres,
    userTags: merged.userTags,
    tags: merged.tags,
    tagNames: merged.tagNames,
    fromSearch: Boolean(fromSearch),
  };
}

/**
 * Fetches MusicBrainz artist metadata (official genres, user tags, country, area, type, life-span).
 *
 * @param {object} ctx
 * @param {{ mbid?: string, name?: string }|string} query
 * @param {object} [options]
 * @returns {object|null}
 */
function getArtistMetadata(ctx, query, options) {
  const opts = options || {};
  let mbid = null;
  let name = '';

  if (typeof query === 'string') {
    if (isValidMbid(query)) {
      mbid = cleanMbid(query);
    } else {
      name = cleanString(query);
    }
  } else if (query && typeof query === 'object') {
    mbid = cleanMbid(query.mbid);
    name = cleanString(query.name || query.artistName || '');
  }

  if (!mbid && !name) {
    return null;
  }

  const mbidCacheKey = mbid ? 'mb:v2:artist:mbid:' + mbid : null;
  const nameCacheKey = name ? 'mb:v2:artist:search:' + normalizeForCompare(name) : null;

  if (!opts.bypassCache) {
    if (mbidCacheKey) {
      const cached = safeCacheGet(ctx, mbidCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    } else if (nameCacheKey) {
      const cached = safeCacheGet(ctx, nameCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    }
  }

  if (mbid) {
    const url = MB_BASE + '/artist/' + encodeURIComponent(mbid) + '?inc=tags+genres&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (res.ok && res.data && typeof res.data === 'object') {
      const normalized = normalizeArtist(res.data, mbid, name, false);
      safeCacheSet(ctx, mbidCacheKey, normalized, TTL_ENTITY_SEC);
      if (normalized && normalized.name) {
        safeCacheSet(ctx, 'mb:v2:artist:search:' + normalizeForCompare(normalized.name), normalized, TTL_SEARCH_SEC);
      }
      return normalized;
    }
    if (res.status === 404) {
      safeCacheSet(ctx, mbidCacheKey, null, TTL_NEGATIVE_SEC);
    }
    if (!name || res.budgetExhausted) {
      return null;
    }
  }

  if (name) {
    if (!opts.bypassCache && nameCacheKey && mbidCacheKey) {
      const cachedSearch = safeCacheGet(ctx, nameCacheKey);
      if (cachedSearch.hit) {
        return cachedSearch.value;
      }
    }

    const lucene = 'artist:"' + escapeLucenePhrase(name) + '"';
    const url = MB_BASE + '/artist?query=' + encodeURIComponent(lucene) + '&limit=5&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (!res.ok || !res.data || !Array.isArray(res.data.artists)) {
      if (res.status === 404) {
        safeCacheSet(ctx, nameCacheKey, null, TTL_NEGATIVE_SEC);
      }
      return null;
    }

    const candidates = res.data.artists;
    let best = null;
    let bestScore = -1;
    let bestNameSim = 0;

    for (let i = 0; i < candidates.length; i += 1) {
      const cand = candidates[i];
      if (!cand || typeof cand !== 'object') {
        continue;
      }
      const mbScore = Number.isFinite(Number(cand.score)) ? Number(cand.score) / 100 : 0.5;
      const nameSim = textMatchScore(name, cand.name);
      const combined = 0.65 * nameSim + 0.35 * mbScore;
      if (combined > bestScore) {
        bestScore = combined;
        bestNameSim = nameSim;
        best = cand;
      }
    }

    if (!best || bestScore < 0.72 || bestNameSim < 0.65) {
      safeCacheSet(ctx, nameCacheKey, null, TTL_NEGATIVE_SEC);
      return null;
    }

    // Never poison mb:v2:artist:mbid:<id> with Lucene search hits (which omit official genres).
    const normalized = normalizeArtist(best, best.id, name, true);
    safeCacheSet(ctx, nameCacheKey, normalized, TTL_SEARCH_SEC);
    return normalized;
  }

  return null;
}

function normalizeReleaseGroup(raw, fallbackMbid, fallbackArtist, fallbackTitle, fromSearch) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const merged = mergeTagsAndGenres(raw);
  const resolvedMbid = cleanMbid(raw.id) || cleanMbid(fallbackMbid) || null;
  const firstReleaseDate = cleanString(raw['first-release-date'] || '') || null;

  return {
    mbid: resolvedMbid,
    title: cleanString(raw.title || fallbackTitle || ''),
    artistName: extractArtistCreditName(raw['artist-credit']) || cleanString(fallbackArtist || ''),
    artistMbids: extractArtistCreditMbids(raw['artist-credit']),
    primaryType: cleanString(raw['primary-type'] || '') || null,
    secondaryTypes: Array.isArray(raw['secondary-types']) ? raw['secondary-types'].slice() : [],
    firstReleaseDate: firstReleaseDate,
    year: parseYear(firstReleaseDate),
    genres: merged.genres,
    userTags: merged.userTags,
    tags: merged.tags,
    tagNames: merged.tagNames,
    coverArtUrl: resolvedMbid ? getCoverArtUrl(resolvedMbid) : null,
    fromSearch: Boolean(fromSearch),
  };
}

/**
 * Fetches MusicBrainz release-group metadata (genres, tags, first-release-date/year, primary type).
 *
 * @param {object} ctx
 * @param {{ mbid?: string, artist?: string, title?: string }} query
 * @param {object} [options]
 * @returns {object|null}
 */
function getReleaseGroupMetadata(ctx, query, options) {
  const opts = options || {};
  const q = query && typeof query === 'object' ? query : {};
  const mbid = cleanMbid(q.mbid);
  const artist = cleanString(q.artist || q.artistName || '');
  const title = cleanString(q.title || q.releaseGroupName || q.releaseName || '');

  if (!mbid && !title) {
    return null;
  }

  const mbidCacheKey = mbid ? 'mb:v2:rg:mbid:' + mbid : null;
  const searchCacheKey = title
    ? 'mb:v2:rg:search:' + normalizeForCompare(artist) + '|' + normalizeForCompare(title)
    : null;

  if (!opts.bypassCache) {
    if (mbidCacheKey) {
      const cached = safeCacheGet(ctx, mbidCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    } else if (searchCacheKey) {
      const cached = safeCacheGet(ctx, searchCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    }
  }

  if (mbid) {
    const url = MB_BASE + '/release-group/' + encodeURIComponent(mbid) + '?inc=tags+genres+artists&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (res.ok && res.data && typeof res.data === 'object') {
      const normalized = normalizeReleaseGroup(res.data, mbid, artist, title, false);
      safeCacheSet(ctx, mbidCacheKey, normalized, TTL_ENTITY_SEC);
      if (searchCacheKey) {
        safeCacheSet(ctx, searchCacheKey, normalized, TTL_SEARCH_SEC);
      }
      return normalized;
    }
    if (res.status === 404) {
      safeCacheSet(ctx, mbidCacheKey, null, TTL_NEGATIVE_SEC);
    }
    if (!title || res.budgetExhausted) {
      return null;
    }
  }

  if (title) {
    if (!opts.bypassCache && searchCacheKey && mbidCacheKey) {
      const cachedSearch = safeCacheGet(ctx, searchCacheKey);
      if (cachedSearch.hit) {
        return cachedSearch.value;
      }
    }

    let lucene = 'releasegroup:"' + escapeLucenePhrase(title) + '"';
    if (artist) {
      lucene += ' AND artist:"' + escapeLucenePhrase(artist) + '"';
    }
    const url = MB_BASE + '/release-group?query=' + encodeURIComponent(lucene) + '&limit=5&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (!res.ok || !res.data || !Array.isArray(res.data['release-groups'])) {
      if (res.status === 404) {
        safeCacheSet(ctx, searchCacheKey, null, TTL_NEGATIVE_SEC);
      }
      return null;
    }

    const candidates = res.data['release-groups'];
    let best = null;
    let bestScore = -1;

    for (let i = 0; i < candidates.length; i += 1) {
      const cand = candidates[i];
      if (!cand || typeof cand !== 'object') {
        continue;
      }
      const mbScore = Number.isFinite(Number(cand.score)) ? Number(cand.score) / 100 : 0.5;
      const titleSim = textMatchScore(title, cand.title);
      const candArtist = extractArtistCreditName(cand['artist-credit']);
      const artistSim = artist ? textMatchScore(artist, candArtist) : 1;
      const albumBonus = cand['primary-type'] === 'Album' ? 0.05 : 0;
      const combined = artist
        ? (0.45 * titleSim + 0.35 * artistSim + 0.20 * mbScore + albumBonus)
        : (0.65 * titleSim + 0.35 * mbScore + albumBonus);

      if (combined > bestScore) {
        bestScore = combined;
        best = cand;
      }
    }

    if (!best || bestScore < 0.55) {
      safeCacheSet(ctx, searchCacheKey, null, TTL_NEGATIVE_SEC);
      return null;
    }

    // Never poison mb:v2:rg:mbid:<id> with Lucene search results.
    const normalized = normalizeReleaseGroup(best, best.id, artist, title, true);
    safeCacheSet(ctx, searchCacheKey, normalized, TTL_SEARCH_SEC);
    return normalized;
  }

  return null;
}

function pickBestRelease(releases) {
  if (!Array.isArray(releases) || releases.length === 0) {
    return null;
  }
  let best = null;
  let bestRank = -1;

  for (let i = 0; i < releases.length; i += 1) {
    const rel = releases[i];
    if (!rel || typeof rel !== 'object') {
      continue;
    }
    let rank = 0;
    const rg = rel['release-group'];
    if (rg && rg.id) {
      rank += 4;
      if (rg['primary-type'] === 'Album') {
        rank += 3;
      } else if (rg['primary-type'] === 'EP') {
        rank += 2;
      } else if (rg['primary-type'] === 'Single') {
        rank += 1;
      }
      const secTypes = Array.isArray(rg['secondary-types']) ? rg['secondary-types'] : [];
      if (secTypes.indexOf('Compilation') !== -1 || secTypes.indexOf('Live') !== -1) {
        rank -= 2;
      }
    }
    if (rel.status === 'Official') {
      rank += 2;
    }
    if (rel.date) {
      rank += 1;
    }
    if (rank > bestRank) {
      bestRank = rank;
      best = rel;
    }
  }
  return best || releases[0];
}

function normalizeRecording(raw, fallbackMbid, fallbackArtist, fallbackTitle, fromSearch) {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const merged = mergeTagsAndGenres(raw);
  const chosenRelease = pickBestRelease(raw.releases);
  const rg = chosenRelease && chosenRelease['release-group'] && typeof chosenRelease['release-group'] === 'object'
    ? chosenRelease['release-group']
    : null;

  const isrcs = [];
  const seenIsrc = new Set();
  if (Array.isArray(raw.isrcs)) {
    for (let i = 0; i < raw.isrcs.length; i += 1) {
      const code = cleanString(raw.isrcs[i]).toUpperCase();
      if (code && !seenIsrc.has(code)) {
        seenIsrc.add(code);
        isrcs.push(code);
      }
    }
  }

  const rgMbid = cleanMbid(rg && rg.id);
  const firstDate =
    (rg && cleanString(rg['first-release-date'] || '')) ||
    cleanString(raw['first-release-date'] || '') ||
    (chosenRelease && cleanString(chosenRelease.date || '')) ||
    null;

  return {
    mbid: cleanMbid(raw.id) || cleanMbid(fallbackMbid) || null,
    title: cleanString(raw.title || fallbackTitle || ''),
    artistName: extractArtistCreditName(raw['artist-credit']) || cleanString(fallbackArtist || ''),
    artistMbids: extractArtistCreditMbids(raw['artist-credit']),
    lengthMs: Number.isFinite(Number(raw.length)) && Number(raw.length) > 0 ? Number(raw.length) : null,
    isrcs: isrcs,
    isrc: isrcs.length > 0 ? isrcs[0] : null,
    releaseMbid: cleanMbid(chosenRelease && chosenRelease.id),
    releaseTitle: chosenRelease ? cleanString(chosenRelease.title || '') || null : null,
    releaseGroupMbid: rgMbid,
    releaseGroupTitle: rg ? cleanString(rg.title || '') || null : null,
    releaseGroupPrimaryType: rg ? cleanString(rg['primary-type'] || '') || null : null,
    firstReleaseDate: firstDate,
    year: parseYear(firstDate),
    genres: merged.genres,
    userTags: merged.userTags,
    tags: merged.tags,
    tagNames: merged.tagNames,
    coverArtUrl: rgMbid ? getCoverArtUrl(rgMbid) : null,
    fromSearch: Boolean(fromSearch),
  };
}

/**
 * Fetches MusicBrainz recording metadata (genres, tags, release-group info, ISRCs).
 *
 * @param {object} ctx
 * @param {{ mbid?: string, artist?: string, title?: string }} query
 * @param {object} [options]
 * @returns {object|null}
 */
function getRecordingMetadata(ctx, query, options) {
  const opts = options || {};
  const q = query && typeof query === 'object' ? query : {};
  const mbid = cleanMbid(q.mbid);
  const artist = cleanString(q.artist || q.artistName || '');
  const title = cleanString(q.title || q.trackName || '');

  if (!mbid && !title) {
    return null;
  }

  const mbidCacheKey = mbid ? 'mb:v2:rec:mbid:' + mbid : null;
  const searchCacheKey = title
    ? 'mb:v2:rec:search:' + normalizeForCompare(artist) + '|' + normalizeForCompare(title)
    : null;

  if (!opts.bypassCache) {
    if (mbidCacheKey) {
      const cached = safeCacheGet(ctx, mbidCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    } else if (searchCacheKey) {
      const cached = safeCacheGet(ctx, searchCacheKey);
      if (cached.hit) {
        return cached.value;
      }
    }
  }

  if (mbid) {
    const url =
      MB_BASE +
      '/recording/' +
      encodeURIComponent(mbid) +
      '?inc=tags+genres+isrcs+artists+releases+release-groups&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (res.ok && res.data && typeof res.data === 'object') {
      const normalized = normalizeRecording(res.data, mbid, artist, title, false);
      safeCacheSet(ctx, mbidCacheKey, normalized, TTL_ENTITY_SEC);
      if (searchCacheKey) {
        safeCacheSet(ctx, searchCacheKey, normalized, TTL_SEARCH_SEC);
      }
      return normalized;
    }
    if (res.status === 404) {
      safeCacheSet(ctx, mbidCacheKey, null, TTL_NEGATIVE_SEC);
    }
    if (!title || res.budgetExhausted) {
      return null;
    }
  }

  if (title) {
    if (!opts.bypassCache && searchCacheKey && mbidCacheKey) {
      const cachedSearch = safeCacheGet(ctx, searchCacheKey);
      if (cachedSearch.hit) {
        return cachedSearch.value;
      }
    }

    let lucene = 'recording:"' + escapeLucenePhrase(title) + '"';
    if (artist) {
      lucene += ' AND artist:"' + escapeLucenePhrase(artist) + '"';
    }
    const url = MB_BASE + '/recording?query=' + encodeURIComponent(lucene) + '&limit=5&fmt=json';
    const res = mbHttpGet(ctx, url, opts);
    if (!res.ok || !res.data || !Array.isArray(res.data.recordings)) {
      if (res.status === 404) {
        safeCacheSet(ctx, searchCacheKey, null, TTL_NEGATIVE_SEC);
      }
      return null;
    }

    const candidates = res.data.recordings;
    let best = null;
    let bestScore = -1;

    for (let i = 0; i < candidates.length; i += 1) {
      const cand = candidates[i];
      if (!cand || typeof cand !== 'object') {
        continue;
      }
      const mbScore = Number.isFinite(Number(cand.score)) ? Number(cand.score) / 100 : 0.5;
      const titleSim = textMatchScore(title, cand.title);
      const candArtist = extractArtistCreditName(cand['artist-credit']);
      const artistSim = artist ? textMatchScore(artist, candArtist) : 1;
      const combined = artist
        ? (0.45 * titleSim + 0.35 * artistSim + 0.20 * mbScore)
        : (0.65 * titleSim + 0.35 * mbScore);

      if (combined > bestScore) {
        bestScore = combined;
        best = cand;
      }
    }

    if (!best || bestScore < 0.55) {
      safeCacheSet(ctx, searchCacheKey, null, TTL_NEGATIVE_SEC);
      return null;
    }

    // Never poison mb:v2:rec:mbid:<id> with Lucene search results.
    const normalized = normalizeRecording(best, best.id, artist, title, true);
    safeCacheSet(ctx, searchCacheKey, normalized, TTL_SEARCH_SEC);
    return normalized;
  }

  return null;
}

module.exports = {
  MB_BASE: MB_BASE,
  CAA_BASE: CAA_BASE,
  USER_AGENT: USER_AGENT,
  normalizeForCompare: normalizeForCompare,
  createRequestBudget: createRequestBudget,
  getArtistMetadata: getArtistMetadata,
  getReleaseGroupMetadata: getReleaseGroupMetadata,
  getRecordingMetadata: getRecordingMetadata,
  getCoverArtUrl: getCoverArtUrl,
};
