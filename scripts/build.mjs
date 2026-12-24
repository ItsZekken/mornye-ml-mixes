#!/usr/bin/env node
/**
 * Zero-dependency deterministic bundler and .sflx packager for Mornye ML Mixes.
 *
 * Outputs (in dist/):
 *   - dist/index.js                    Standalone ES2020 bundle for QuickJS (no require/import/export/async/await/Promise)
 *   - dist/mornye-ml-mixes.sflx        Reproducible ZIP_DEFLATED (level 9) Mornye extension package
 *   - dist/mornye-ml-mixes.sflx.sha256 Standard sha256sum file for the .sflx artifact
 *   - dist/registry-entry.json         Snippet for mornyeapp/Mornye-Extension registry.json
 *
 * Flags:
 *   --verify    Build twice from scratch and assert byte-for-byte identical SHA-256,
 *               plus full ZIP integrity and manifest/icon validation.
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const SRC_ENTRY = path.join(ROOT_DIR, 'src', 'index.js');
const MANIFEST_PATH = path.join(ROOT_DIR, 'manifest.json');
const ICON_PATH = path.join(ROOT_DIR, 'assets', 'icon.png');
const LICENSE_PATH = path.join(ROOT_DIR, 'LICENSE');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const BUNDLE_PATH = path.join(DIST_DIR, 'index.js');
const SFLX_FILENAME = 'mornye-ml-mixes.sflx';
const SFLX_PATH = path.join(DIST_DIR, SFLX_FILENAME);
const SHA256_PATH = path.join(DIST_DIR, `${SFLX_FILENAME}.sha256`);
const REGISTRY_ENTRY_PATH = path.join(DIST_DIR, 'registry-entry.json');
const ROOT_REGISTRY_PATH = path.join(ROOT_DIR, 'registry.json');

// Deterministic ZIP metadata: 2020-01-01 00:00:00 UTC, Unix -rw-r--r-- (0100644)
const DOS_TIME_2020 = 0x0000;
const DOS_DATE_2020 = ((2020 - 1980) << 9) | (1 << 5) | 1; // 0x5021
const UNIX_FILE_MODE = 0o100644;
const ZIP_VERSION_MADE_BY = (3 << 8) | 20; // Unix (3) + ZIP 2.0 (20)
const ZIP_VERSION_NEEDED = 20;
const ZIP_METHOD_DEFLATED = 8;

const EXPECTED_SFLX_ENTRIES = ['LICENSE', 'icon.png', 'index.js', 'manifest.json'];

// ---------------------------------------------------------------------------
// Lightweight JS scanner (skips comments, strings, templates, regex literals)
// ---------------------------------------------------------------------------

const REGEX_PRECEDING_KEYWORDS = new Set([
  'return', 'case', 'throw', 'in', 'instanceof', 'typeof', 'void', 'delete', 'new', 'do', 'else', 'of',
]);

const REGEX_PRECEDING_PUNCT = new Set([
  '(', '[', '{', ',', ';', ':', '=', '!', '?', '&', '|', '^', '~', '+', '-', '*', '%', '<', '>',
]);

function isIdentStart(ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_' || ch === '$';
}

function isIdentPart(ch) {
  return isIdentStart(ch) || (ch >= '0' && ch <= '9');
}

/**
 * Tokenizes JS source enough to reliably locate identifiers, strings, and punctuation
 * while ignoring comments, string contents, and regex literals.
 */
function scanJsTokens(code) {
  const tokens = [];
  const len = code.length;
  let i = 0;
  const templateBraceStack = [];

  while (i < len) {
    const ch = code[i];
    const next = code[i + 1];

    // Whitespace
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === '\f' || ch === '\v') {
      i++;
      continue;
    }

    // Line comment
    if (ch === '/' && next === '/') {
      i += 2;
      while (i < len && code[i] !== '\n') i++;
      continue;
    }

    // Block comment
    if (ch === '/' && next === '*') {
      i += 2;
      while (i < len && !(code[i] === '*' && code[i + 1] === '/')) i++;
      i += 2;
      continue;
    }

    // Single or double quoted string
    if (ch === '\'' || ch === '"') {
      const quote = ch;
      const start = i;
      i++;
      let value = '';
      while (i < len && code[i] !== quote) {
        if (code[i] === '\\' && i + 1 < len) {
          const esc = code[i + 1];
          if (esc === 'n') value += '\n';
          else if (esc === 'r') value += '\r';
          else if (esc === 't') value += '\t';
          else value += esc;
          i += 2;
        } else {
          value += code[i];
          i++;
        }
      }
      i++; // closing quote
      tokens.push({ type: 'string', value, raw: code.slice(start, i), start, end: i });
      continue;
    }

    // Template literal start or continuation after closing } of ${...}
    if (ch === '`' || (ch === '}' && templateBraceStack.length > 0 && templateBraceStack[templateBraceStack.length - 1] === 0)) {
      if (ch === '}') {
        templateBraceStack.pop();
      }
      const start = i;
      i++;
      while (i < len) {
        if (code[i] === '\\' && i + 1 < len) {
          i += 2;
          continue;
        }
        if (code[i] === '$' && code[i + 1] === '{') {
          templateBraceStack.push(0);
          i += 2;
          break;
        }
        if (code[i] === '`') {
          i++;
          break;
        }
        i++;
      }
      tokens.push({ type: 'template', raw: code.slice(start, i), start, end: i });
      continue;
    }

    // Track braces inside template ${...} expressions
    if (ch === '{' && templateBraceStack.length > 0) {
      templateBraceStack[templateBraceStack.length - 1]++;
      tokens.push({ type: 'punct', value: ch, start: i, end: i + 1 });
      i++;
      continue;
    }
    if (ch === '}' && templateBraceStack.length > 0) {
      templateBraceStack[templateBraceStack.length - 1]--;
      tokens.push({ type: 'punct', value: ch, start: i, end: i + 1 });
      i++;
      continue;
    }

    // Regex literal vs division operator
    if (ch === '/') {
      const prev = tokens[tokens.length - 1];
      const canStartRegex =
        !prev ||
        (prev.type === 'punct' && REGEX_PRECEDING_PUNCT.has(prev.value)) ||
        (prev.type === 'ident' && REGEX_PRECEDING_KEYWORDS.has(prev.value));

      if (canStartRegex) {
        const start = i;
        i++;
        let inCharClass = false;
        while (i < len) {
          if (code[i] === '\\' && i + 1 < len) {
            i += 2;
            continue;
          }
          if (code[i] === '[') inCharClass = true;
          else if (code[i] === ']') inCharClass = false;
          else if (code[i] === '/' && !inCharClass) {
            i++;
            while (i < len && /[a-z]/i.test(code[i])) i++;
            break;
          }
          i++;
        }
        tokens.push({ type: 'regex', raw: code.slice(start, i), start, end: i });
        continue;
      }
    }

    // Identifier / keyword
    if (isIdentStart(ch)) {
      const start = i;
      i++;
      while (i < len && isIdentPart(code[i])) i++;
      tokens.push({ type: 'ident', value: code.slice(start, i), start, end: i });
      continue;
    }

    // Number
    if ((ch >= '0' && ch <= '9') || (ch === '.' && next >= '0' && next <= '9')) {
      const start = i;
      i++;
      while (i < len && /[0-9a-fA-FxXoObBeE._+-]/.test(code[i])) {
        if ((code[i] === '+' || code[i] === '-') && code[i - 1] !== 'e' && code[i - 1] !== 'E') {
          break;
        }
        i++;
      }
      tokens.push({ type: 'number', value: code.slice(start, i), start, end: i });
      continue;
    }

    // Multi-char ++ / -- so `x++ / 2` is parsed as division, not regex
    if ((ch === '+' && next === '+') || (ch === '-' && next === '-')) {
      tokens.push({ type: 'punct', value: ch + next, start: i, end: i + 2 });
      i += 2;
      continue;
    }

    // Punctuation
    tokens.push({ type: 'punct', value: ch, start: i, end: i + 1 });
    i++;
  }

  return tokens;
}

// ---------------------------------------------------------------------------
// Zero-dependency CommonJS -> Standalone ES2020 IIFE Bundler
// ---------------------------------------------------------------------------

function toPosixModuleId(absPath) {
  return path.relative(ROOT_DIR, absPath).split(path.sep).join('/');
}

function resolveLocalModule(fromAbsPath, specifier) {
  if (!specifier.startsWith('./') && !specifier.startsWith('../')) {
    throw new Error(
      `Disallowed external/non-relative require("${specifier}") in ${toPosixModuleId(fromAbsPath)}. ` +
      'Mornye QuickJS extensions must have zero runtime dependencies.'
    );
  }
  const baseDir = path.dirname(fromAbsPath);
  const candidate = path.resolve(baseDir, specifier);
  const attempts = [candidate, `${candidate}.js`, path.join(candidate, 'index.js')];

  for (const filePath of attempts) {
    if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      const normalizedRoot = ROOT_DIR.endsWith(path.sep) ? ROOT_DIR : ROOT_DIR + path.sep;
      if (!filePath.startsWith(normalizedRoot)) {
        throw new Error(`Module path escapes repository root: ${filePath}`);
      }
      return filePath;
    }
  }
  throw new Error(
    `Cannot resolve local module "${specifier}" required from ${toPosixModuleId(fromAbsPath)}`
  );
}

/**
 * Discovers all local modules reachable from entryPath and rewrites every
 * require('./...') call to __req("src/...").
 */
function bundleEntry(entryPath) {
  if (!fs.existsSync(entryPath)) {
    throw new Error(`Entry file not found: ${entryPath}`);
  }

  const visited = new Map(); // moduleId -> transformed source
  const queue = [path.resolve(entryPath)];

  while (queue.length > 0) {
    const absPath = queue.shift();
    const moduleId = toPosixModuleId(absPath);
    if (visited.has(moduleId)) continue;

    const rawSource = fs.readFileSync(absPath, 'utf8').replace(/\r\n/g, '\n');
    if (absPath.endsWith('.json')) {
      JSON.parse(rawSource);
      visited.set(moduleId, `module.exports = ${rawSource.trim()};\n`);
      continue;
    }

    const tokens = scanJsTokens(rawSource);
    const replacements = [];

    for (let idx = 0; idx < tokens.length; idx++) {
      const tok = tokens[idx];
      if (tok.type !== 'ident' || tok.value !== 'require') continue;

      const prev = tokens[idx - 1];
      if (prev && prev.type === 'punct' && prev.value === '.') continue;

      const openParen = tokens[idx + 1];
      if (!openParen || openParen.type !== 'punct' || openParen.value !== '(') continue;

      const arg = tokens[idx + 2];
      const closeParen = tokens[idx + 3];
      if (
        !arg ||
        arg.type !== 'string' ||
        !closeParen ||
        closeParen.type !== 'punct' ||
        closeParen.value !== ')'
      ) {
        throw new Error(
          `Dynamic or non-literal require() found in ${moduleId} at offset ${tok.start}. ` +
          'All require() calls must use static relative string literals.'
        );
      }

      const depAbsPath = resolveLocalModule(absPath, arg.value);
      const depId = toPosixModuleId(depAbsPath);
      if (!visited.has(depId)) {
        queue.push(depAbsPath);
      }

      replacements.push({
        start: tok.start,
        end: closeParen.end,
        text: `__req(${JSON.stringify(depId)})`,
      });
    }

    // Apply replacements back-to-front so offsets stay valid
    let transformed = rawSource;
    for (let r = replacements.length - 1; r >= 0; r--) {
      const { start, end, text } = replacements[r];
      transformed = transformed.slice(0, start) + text + transformed.slice(end);
    }

    visited.set(moduleId, transformed);
  }

  // Deterministic module ordering
  const sortedIds = Array.from(visited.keys()).sort();
  const entryId = toPosixModuleId(path.resolve(entryPath));

  const lines = [];
  lines.push('/* Mornye ML Mixes - Bundled standalone ES2020 extension for QuickJS */');
  lines.push('(function () {');
  lines.push('  "use strict";');
  lines.push('  var __modules = Object.create(null);');
  lines.push('  var __cache = Object.create(null);');
  lines.push('  function __req(id) {');
  lines.push('    if (Object.prototype.hasOwnProperty.call(__cache, id)) {');
  lines.push('      return __cache[id].exports;');
  lines.push('    }');
  lines.push('    var factory = __modules[id];');
  lines.push('    if (!factory) {');
  lines.push('      throw new Error("Module not found in bundle: " + id);');
  lines.push('    }');
  lines.push('    var mod = { exports: {} };');
  lines.push('    __cache[id] = mod;');
  lines.push('    factory(__req, mod, mod.exports);');
  lines.push('    return mod.exports;');
  lines.push('  }');
  lines.push('');

  for (const id of sortedIds) {
    lines.push(`  // --- ${id} ---`);
    lines.push(`  __modules[${JSON.stringify(id)}] = function (__req, module, exports) {`);
    const body = visited.get(id).trimEnd();
    lines.push(body);
    lines.push('  };');
    lines.push('');
  }

  lines.push(`  __req(${JSON.stringify(entryId)});`);
  lines.push('})();');
  lines.push('');

  return {
    code: lines.join('\n'),
    moduleIds: sortedIds,
  };
}

/**
 * Verifies the bundled dist/index.js conforms to QuickJS synchronous single-file rules.
 */
function verifyBundle(bundlePath, code) {
  // 1. Native JS syntax check
  execFileSync(process.execPath, ['--check', bundlePath], { stdio: 'pipe' });

  // 2. Token-level static checks (no require(), import, export, async, await, Promise)
  const tokens = scanJsTokens(code);
  const violations = [];

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok.type !== 'ident') continue;

    const prev = tokens[i - 1];
    const next = tokens[i + 1];
    const isPropertyAccess = prev && prev.type === 'punct' && prev.value === '.';
    const isObjectKey = next && next.type === 'punct' && next.value === ':';

    if (tok.value === 'require' && !isPropertyAccess && next && next.type === 'punct' && next.value === '(') {
      violations.push(`Runtime require() call at offset ${tok.start}`);
    } else if (tok.value === 'import' && !isPropertyAccess && !isObjectKey) {
      violations.push(`ES module import keyword at offset ${tok.start}`);
    } else if (tok.value === 'export' && !isPropertyAccess && !isObjectKey) {
      violations.push(`ES module export keyword at offset ${tok.start}`);
    } else if (tok.value === 'async' && !isPropertyAccess && !isObjectKey) {
      violations.push(`Forbidden async keyword at offset ${tok.start}`);
    } else if (tok.value === 'await' && !isPropertyAccess && !isObjectKey) {
      violations.push(`Forbidden await keyword at offset ${tok.start}`);
    } else if (tok.value === 'Promise' && !isPropertyAccess && !isObjectKey) {
      if (prev && prev.type === 'ident' && prev.value === 'new') {
        violations.push(`Forbidden new Promise at offset ${prev.start}`);
      } else if (next && next.type === 'punct' && next.value === '.') {
        violations.push(`Forbidden Promise.* usage at offset ${tok.start}`);
      }
    }
  }

  if (violations.length > 0) {
    throw new Error(
      `Bundle verification failed for ${bundlePath}:\n  - ${violations.join('\n  - ')}`
    );
  }
}

// ---------------------------------------------------------------------------
// Pure-Node Deterministic ZIP Writer & Reader (ZIP_DEFLATED level 9)
// ---------------------------------------------------------------------------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buffer) {
  if (typeof zlib.crc32 === 'function') {
    return zlib.crc32(buffer) >>> 0;
  }
  let crc = 0xffffffff;
  for (let i = 0; i < buffer.length; i++) {
    crc = CRC32_TABLE[(crc ^ buffer[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Builds a deterministic standard ZIP buffer (ZIP_DEFLATED level 9, fixed timestamp,
 * sorted ASCII filenames, fixed Unix 0644 permissions).
 */
function createDeterministicZip(entries) {
  const sorted = [...entries].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of sorted) {
    const nameBuf = Buffer.from(entry.name, 'utf8');
    const rawData = Buffer.isBuffer(entry.data) ? entry.data : Buffer.from(entry.data);
    const compressed = zlib.deflateRawSync(rawData, { level: 9 });
    const checksum = crc32(rawData);

    // Local File Header (30 bytes + filename)
    const lfh = Buffer.alloc(30 + nameBuf.length);
    lfh.writeUInt32LE(0x04034b50, 0);
    lfh.writeUInt16LE(ZIP_VERSION_NEEDED, 4);
    lfh.writeUInt16LE(0x0000, 6); // flags
    lfh.writeUInt16LE(ZIP_METHOD_DEFLATED, 8);
    lfh.writeUInt16LE(DOS_TIME_2020, 10);
    lfh.writeUInt16LE(DOS_DATE_2020, 12);
    lfh.writeUInt32LE(checksum, 14);
    lfh.writeUInt32LE(compressed.length, 18);
    lfh.writeUInt32LE(rawData.length, 22);
    lfh.writeUInt16LE(nameBuf.length, 26);
    lfh.writeUInt16LE(0, 28); // extra length
    nameBuf.copy(lfh, 30);

    localParts.push(lfh, compressed);

    // Central Directory Header (46 bytes + filename)
    const cdh = Buffer.alloc(46 + nameBuf.length);
    cdh.writeUInt32LE(0x02014b50, 0);
    cdh.writeUInt16LE(ZIP_VERSION_MADE_BY, 4);
    cdh.writeUInt16LE(ZIP_VERSION_NEEDED, 6);
    cdh.writeUInt16LE(0x0000, 8);
    cdh.writeUInt16LE(ZIP_METHOD_DEFLATED, 10);
    cdh.writeUInt16LE(DOS_TIME_2020, 12);
    cdh.writeUInt16LE(DOS_DATE_2020, 14);
    cdh.writeUInt32LE(checksum, 16);
    cdh.writeUInt32LE(compressed.length, 20);
    cdh.writeUInt32LE(rawData.length, 24);
    cdh.writeUInt16LE(nameBuf.length, 28);
    cdh.writeUInt16LE(0, 30); // extra length
    cdh.writeUInt16LE(0, 32); // comment length
    cdh.writeUInt16LE(0, 34); // disk start
    cdh.writeUInt16LE(0, 36); // internal attrs
    cdh.writeUInt32LE((UNIX_FILE_MODE << 16) >>> 0, 38); // external attrs
    cdh.writeUInt32LE(offset, 42);
    nameBuf.copy(cdh, 46);

    centralParts.push(cdh);
    offset += lfh.length + compressed.length;
  }

  const centralDir = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(sorted.length, 8);
  eocd.writeUInt16LE(sorted.length, 10);
  eocd.writeUInt32LE(centralDir.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralDir, eocd]);
}

/**
 * Parses and verifies a generated .sflx ZIP buffer end-to-end:
 * checks EOCD, Central Directory, Local Headers, CRC-32, Deflate decompression,
 * deterministic timestamp/mode, and exact expected entry list.
 */
function verifyZipArchive(zipBuf) {
  if (zipBuf.length < 22) {
    throw new Error('Invalid ZIP: buffer too small');
  }

  // Locate EOCD signature at end of archive
  const eocdOffset = zipBuf.length - 22;
  if (zipBuf.readUInt32LE(eocdOffset) !== 0x06054b50) {
    throw new Error('Invalid ZIP: missing End of Central Directory signature');
  }

  const entryCount = zipBuf.readUInt16LE(eocdOffset + 10);
  const cdSize = zipBuf.readUInt32LE(eocdOffset + 12);
  const cdOffset = zipBuf.readUInt32LE(eocdOffset + 16);

  if (cdOffset + cdSize !== eocdOffset) {
    throw new Error('Invalid ZIP: Central Directory bounds mismatch');
  }

  const names = [];
  let ptr = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (zipBuf.readUInt32LE(ptr) !== 0x02014b50) {
      throw new Error(`Invalid ZIP: bad Central Directory signature at entry ${i}`);
    }
    const method = zipBuf.readUInt16LE(ptr + 10);
    const modTime = zipBuf.readUInt16LE(ptr + 12);
    const modDate = zipBuf.readUInt16LE(ptr + 14);
    const expectedCrc = zipBuf.readUInt32LE(ptr + 16);
    const compSize = zipBuf.readUInt32LE(ptr + 20);
    const uncompSize = zipBuf.readUInt32LE(ptr + 24);
    const nameLen = zipBuf.readUInt16LE(ptr + 28);
    const extraLen = zipBuf.readUInt16LE(ptr + 30);
    const commentLen = zipBuf.readUInt16LE(ptr + 32);
    const extAttrs = zipBuf.readUInt32LE(ptr + 38);
    const lfhOffset = zipBuf.readUInt32LE(ptr + 42);
    const name = zipBuf.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');

    if (method !== ZIP_METHOD_DEFLATED) {
      throw new Error(`ZIP entry "${name}" is not ZIP_DEFLATED (method=${method})`);
    }
    if (modTime !== DOS_TIME_2020 || modDate !== DOS_DATE_2020) {
      throw new Error(`ZIP entry "${name}" does not have deterministic 2020-01-01 timestamp`);
    }
    if ((extAttrs >>> 16) !== UNIX_FILE_MODE) {
      throw new Error(`ZIP entry "${name}" does not have deterministic 0100644 permissions`);
    }

    // Read & inflate local entry
    if (zipBuf.readUInt32LE(lfhOffset) !== 0x04034b50) {
      throw new Error(`Invalid ZIP: bad Local File Header for "${name}"`);
    }
    const lfhNameLen = zipBuf.readUInt16LE(lfhOffset + 26);
    const lfhExtraLen = zipBuf.readUInt16LE(lfhOffset + 28);
    const dataStart = lfhOffset + 30 + lfhNameLen + lfhExtraLen;
    const compData = zipBuf.subarray(dataStart, dataStart + compSize);
    const inflated = zlib.inflateRawSync(compData);

    if (inflated.length !== uncompSize) {
      throw new Error(`ZIP entry "${name}" uncompressed size mismatch`);
    }
    if (crc32(inflated) !== expectedCrc) {
      throw new Error(`ZIP entry "${name}" CRC-32 mismatch`);
    }

    names.push(name);
    ptr += 46 + nameLen + extraLen + commentLen;
  }

  if (JSON.stringify(names) !== JSON.stringify(EXPECTED_SFLX_ENTRIES)) {
    throw new Error(
      `Unexpected .sflx entries: got [${names.join(', ')}], expected [${EXPECTED_SFLX_ENTRIES.join(', ')}]`
    );
  }

  return names;
}

// ---------------------------------------------------------------------------
// Asset & Manifest Validation + Registry Entry Generation
// ---------------------------------------------------------------------------

function validatePngIcon(iconBuf) {
  const pngSig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (iconBuf.length < 24 || !iconBuf.subarray(0, 8).equals(pngSig)) {
    throw new Error('assets/icon.png is not a valid PNG file');
  }
  const chunkType = iconBuf.subarray(12, 16).toString('ascii');
  if (chunkType !== 'IHDR') {
    throw new Error('assets/icon.png is missing IHDR chunk');
  }
  const width = iconBuf.readUInt32BE(16);
  const height = iconBuf.readUInt32BE(20);
  if (width !== 512 || height !== 512) {
    throw new Error(`assets/icon.png must be 512x512, got ${width}x${height}`);
  }
  return { width, height };
}

const ALLOWED_EXTENSION_TYPES = new Set([
  'metadata_provider',
  'download_provider',
  'lyrics_provider',
]);

const ALLOWED_SETTING_TYPES = new Set([
  'string',
  'number',
  'boolean',
  'select',
  'button',
]);

function loadAndValidateManifest() {
  if (!fs.existsSync(MANIFEST_PATH)) {
    throw new Error(`manifest.json not found at ${MANIFEST_PATH}`);
  }
  const raw = fs.readFileSync(MANIFEST_PATH, 'utf8');
  if (Buffer.byteLength(raw, 'utf8') > 1024 * 1024) {
    throw new Error('manifest.json exceeds Mornye 1 MiB size limit');
  }

  let manifest;
  try {
    manifest = JSON.parse(raw);
  } catch (err) {
    throw new Error(`manifest.json is not valid JSON: ${err.message}`);
  }

  // Required fields per Mornye rust_backend/crates/extensions/src/manifest.rs & storage.rs
  if (
    typeof manifest.name !== 'string' ||
    manifest.name.length < 1 ||
    manifest.name.length > 128 ||
    !/^[a-z0-9][a-z0-9._-]*$/.test(manifest.name)
  ) {
    throw new Error(
      `manifest.json "name" must be 1..=128 chars matching /^[a-z0-9][a-z0-9._-]*$/, got ${JSON.stringify(manifest.name)}`
    );
  }
  if (
    typeof manifest.version !== 'string' ||
    !/^\d+\.\d+\.\d+([-.+][0-9A-Za-z.-]+)?$/.test(manifest.version)
  ) {
    throw new Error(`manifest.json "version" is not valid semver: ${JSON.stringify(manifest.version)}`);
  }
  if (typeof manifest.description !== 'string' || manifest.description.trim() === '') {
    throw new Error('manifest.json missing required non-empty string "description"');
  }
  if (!Array.isArray(manifest.type) || manifest.type.length === 0) {
    throw new Error('manifest.json "type" must be a non-empty string array');
  }
  for (const t of manifest.type) {
    if (typeof t !== 'string' || !ALLOWED_EXTENSION_TYPES.has(t)) {
      throw new Error(
        `manifest.json contains unsupported type ${JSON.stringify(t)}; allowed: ${Array.from(ALLOWED_EXTENSION_TYPES).join(', ')}`
      );
    }
  }

  if (manifest.icon !== undefined) {
    if (typeof manifest.icon !== 'string' || /[/\\]|\.\./.test(manifest.icon)) {
      throw new Error(`manifest.json "icon" must be a flat root filename, got ${JSON.stringify(manifest.icon)}`);
    }
    if (manifest.icon !== 'icon.png') {
      throw new Error(`manifest.json "icon" must match packaged "icon.png", got ${JSON.stringify(manifest.icon)}`);
    }
  }

  if (manifest.capabilities && typeof manifest.capabilities === 'object') {
    const { actionTimeoutSeconds, networkTimeoutSeconds } = manifest.capabilities;
    if (actionTimeoutSeconds !== undefined) {
      if (!Number.isInteger(actionTimeoutSeconds) || actionTimeoutSeconds < 1 || actionTimeoutSeconds > 120) {
        throw new Error(
          `manifest.json capabilities.actionTimeoutSeconds must be an integer in 1..=120, got ${actionTimeoutSeconds}`
        );
      }
    }
    if (networkTimeoutSeconds !== undefined) {
      if (typeof networkTimeoutSeconds !== 'number' || networkTimeoutSeconds < 5 || networkTimeoutSeconds > 300) {
        throw new Error(
          `manifest.json capabilities.networkTimeoutSeconds must be a number in 5..=300, got ${networkTimeoutSeconds}`
        );
      }
    }
  }

  if (manifest.settings !== undefined) {
    if (!Array.isArray(manifest.settings)) {
      throw new Error('manifest.json "settings" must be an array');
    }
    const seenKeys = new Set();
    for (const s of manifest.settings) {
      if (!s || typeof s !== 'object') {
        throw new Error('manifest.json setting entry must be an object');
      }
      if (typeof s.key !== 'string' || s.key.trim() === '') {
        throw new Error('manifest.json setting missing non-empty "key"');
      }
      if (seenKeys.has(s.key)) {
        throw new Error(`manifest.json duplicate setting key "${s.key}"`);
      }
      seenKeys.add(s.key);
      if (typeof s.type !== 'string' || !ALLOWED_SETTING_TYPES.has(s.type)) {
        throw new Error(`manifest.json setting "${s.key}" has invalid type ${JSON.stringify(s.type)}`);
      }
      if (typeof s.label !== 'string' || s.label.trim() === '') {
        throw new Error(`manifest.json setting "${s.key}" missing non-empty "label"`);
      }
      if (s.type === 'select') {
        if (!Array.isArray(s.options) || s.options.length === 0 || !s.options.every((o) => typeof o === 'string')) {
          throw new Error(`manifest.json select setting "${s.key}" requires non-empty string[] "options"`);
        }
      }
      if (s.type === 'button') {
        if (typeof s.action !== 'string' || s.action.trim() === '') {
          throw new Error(`manifest.json button setting "${s.key}" requires non-empty string "action"`);
        }
      }
    }
  }

  return { raw: raw.replace(/\r\n/g, '\n'), parsed: manifest };
}

function getDeterministicUpdatedAt() {
  if (process.env.SOURCE_DATE_EPOCH) {
    const epochSec = Number(process.env.SOURCE_DATE_EPOCH);
    if (Number.isFinite(epochSec)) {
      return new Date(epochSec * 1000).toISOString().replace(/\.\d{3}Z$/, 'Z');
    }
  }
  return `${new Date().toISOString().slice(0, 10)}T00:00:00Z`;
}

function buildRegistryEntry(manifest, sha256) {
  const repoUrl =
    manifest.homepage ||
    manifest.repository ||
    'https://github.com/ItsZekken/mornye-ml-mixes';
  const cleanRepo = repoUrl.replace(/\/+$/, '').replace(/\.git$/, '');
  const ghMatch = cleanRepo.match(/^https:\/\/github\.com\/([^/]+)\/([^/]+)$/);
  const rawBase = ghMatch
    ? `https://raw.githubusercontent.com/${ghMatch[1]}/${ghMatch[2]}/main`
    : `${cleanRepo}/raw/main`;

  const downloadUrl =
    process.env.MORNYE_DOWNLOAD_URL ||
    `${cleanRepo}/releases/download/v${manifest.version}/${SFLX_FILENAME}`;

  const entry = {
    id: manifest.name,
    name: manifest.name,
    display_name: manifest.displayName || manifest.name,
    version: manifest.version,
    description: manifest.description,
    download_url: downloadUrl,
    sha256,
    icon_url: `${rawBase}/assets/icon.png`,
    category: 'integration',
    tags: ['listenbrainz', 'metadata', 'homefeed', 'ml', 'recommendations'],
    downloads: 0,
    updated_at: getDeterministicUpdatedAt(),
  };

  if (typeof manifest.minAppVersion === 'string' && manifest.minAppVersion.trim() !== '') {
    entry.min_app_version = manifest.minAppVersion;
  }

  return entry;
}

function validateHttpsUrl(rawUrl, label) {
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(`registry.json ${label} is not a valid URL: ${JSON.stringify(rawUrl)}`);
  }
  if (parsed.protocol !== 'https:' || !parsed.hostname) {
    throw new Error(`registry.json ${label} must use https:// with a valid host: ${JSON.stringify(rawUrl)}`);
  }
  return parsed;
}

function validateRootRegistry(manifest, builtSha256) {
  if (!fs.existsSync(ROOT_REGISTRY_PATH)) {
    return null;
  }
  const raw = fs.readFileSync(ROOT_REGISTRY_PATH, 'utf8');
  if (Buffer.byteLength(raw, 'utf8') > 4 * 1024 * 1024) {
    throw new Error('registry.json exceeds Mornye 4 MiB registry size limit');
  }
  let registry;
  try {
    registry = JSON.parse(raw);
  } catch (err) {
    throw new Error(`registry.json is not valid JSON: ${err.message}`);
  }
  if (!registry || typeof registry !== 'object' || Array.isArray(registry)) {
    throw new Error('registry.json top-level value must be a JSON object');
  }
  if (!Number.isInteger(registry.version) || registry.version < 1) {
    throw new Error(`registry.json "version" must be a positive integer, got ${JSON.stringify(registry.version)}`);
  }
  if (!Array.isArray(registry.extensions) || registry.extensions.length === 0) {
    throw new Error('registry.json "extensions" must be a non-empty array');
  }
  const entry = registry.extensions.find((ext) => ext && ext.id === manifest.name);
  if (!entry) {
    throw new Error(`registry.json does not contain an extension entry with id "${manifest.name}"`);
  }
  if (entry.name !== manifest.name) {
    throw new Error(`registry.json entry.name (${JSON.stringify(entry.name)}) does not match manifest.json name (${JSON.stringify(manifest.name)})`);
  }
  if (entry.version !== manifest.version) {
    throw new Error(`registry.json entry.version (${JSON.stringify(entry.version)}) does not match manifest.json version (${JSON.stringify(manifest.version)})`);
  }
  if (typeof entry.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(entry.sha256)) {
    throw new Error(`registry.json entry.sha256 must be 64 lowercase hex chars, got ${JSON.stringify(entry.sha256)}`);
  }
  if (entry.sha256 !== builtSha256) {
    throw new Error(`registry.json entry.sha256 (${entry.sha256}) does not match built .sflx SHA-256 (${builtSha256})`);
  }
  const downloadParsed = validateHttpsUrl(entry.download_url, 'entry.download_url');
  if (!downloadParsed.pathname.toLowerCase().endsWith('.sflx')) {
    throw new Error(`registry.json entry.download_url path must end with .sflx: ${JSON.stringify(entry.download_url)}`);
  }
  if (entry.icon_url !== undefined && entry.icon_url !== '') {
    validateHttpsUrl(entry.icon_url, 'entry.icon_url');
  }
  if (entry.runtime !== undefined && String(entry.runtime).trim() !== '' && String(entry.runtime).trim().toLowerCase() !== 'javascript') {
    throw new Error(`registry.json entry.runtime must be empty or "javascript", got ${JSON.stringify(entry.runtime)}`);
  }
  if (typeof manifest.minAppVersion === 'string' && manifest.minAppVersion.trim() !== '') {
    if (entry.min_app_version !== manifest.minAppVersion) {
      throw new Error(`registry.json entry.min_app_version (${JSON.stringify(entry.min_app_version)}) does not match manifest.json minAppVersion (${JSON.stringify(manifest.minAppVersion)})`);
    }
  }
  return entry;
}

function sha256Hex(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

// ---------------------------------------------------------------------------
// Build Pipeline
// ---------------------------------------------------------------------------

function runBuild() {
  fs.mkdirSync(DIST_DIR, { recursive: true });

  // 1. Validate inputs
  const { raw: manifestRaw, parsed: manifest } = loadAndValidateManifest();
  if (!fs.existsSync(ICON_PATH)) {
    throw new Error(`Icon not found at ${ICON_PATH}`);
  }
  if (!fs.existsSync(LICENSE_PATH)) {
    throw new Error(`LICENSE not found at ${LICENSE_PATH}`);
  }

  const iconBuf = fs.readFileSync(ICON_PATH);
  validatePngIcon(iconBuf);
  const licenseBuf = Buffer.from(fs.readFileSync(LICENSE_PATH, 'utf8').replace(/\r\n/g, '\n'), 'utf8');
  const manifestBuf = Buffer.from(manifestRaw, 'utf8');

  // 2. Bundle src/index.js -> dist/index.js
  const { code: bundleCode, moduleIds } = bundleEntry(SRC_ENTRY);
  fs.writeFileSync(BUNDLE_PATH, bundleCode, 'utf8');
  verifyBundle(BUNDLE_PATH, bundleCode);
  const bundleBuf = Buffer.from(bundleCode, 'utf8');

  // 3. Package deterministic dist/mornye-ml-mixes.sflx
  const sflxBuf = createDeterministicZip([
    { name: 'manifest.json', data: manifestBuf },
    { name: 'index.js', data: bundleBuf },
    { name: 'icon.png', data: iconBuf },
    { name: 'LICENSE', data: licenseBuf },
  ]);
  fs.writeFileSync(SFLX_PATH, sflxBuf);
  const verifiedEntries = verifyZipArchive(sflxBuf);

  // 4. Write SHA-256 & registry-entry.json, and validate root registry.json
  const sflxSha256 = sha256Hex(sflxBuf);
  const bundleSha256 = sha256Hex(bundleBuf);
  fs.writeFileSync(SHA256_PATH, `${sflxSha256}  ${SFLX_FILENAME}\n`, 'utf8');

  const registryEntry = buildRegistryEntry(manifest, sflxSha256);
  // Remove undefined keys cleanly
  const cleanEntry = JSON.parse(JSON.stringify(registryEntry));
  fs.writeFileSync(REGISTRY_ENTRY_PATH, `${JSON.stringify(cleanEntry, null, 2)}\n`, 'utf8');

  const validatedRootRegistry = validateRootRegistry(manifest, sflxSha256);

  return {
    manifest,
    moduleIds,
    verifiedEntries,
    bundleBuf,
    bundleSha256,
    sflxBuf,
    sflxSha256,
    validatedRootRegistry,
  };
}

function main() {
  const args = new Set(process.argv.slice(2));
  const verifyMode = args.has('--verify');

  const first = runBuild();

  if (verifyMode) {
    const second = runBuild();
    if (
      first.bundleSha256 !== second.bundleSha256 ||
      Buffer.compare(first.bundleBuf, second.bundleBuf) !== 0
    ) {
      throw new Error(
        `Non-deterministic bundle output! Build 1=${first.bundleSha256}, Build 2=${second.bundleSha256}`
      );
    }
    if (
      first.sflxSha256 !== second.sflxSha256 ||
      Buffer.compare(first.sflxBuf, second.sflxBuf) !== 0
    ) {
      throw new Error(
        `Non-deterministic .sflx output! Build 1=${first.sflxSha256}, Build 2=${second.sflxSha256}`
      );
    }
    console.log(`[verify] Determinism confirmed across 2 full builds (SHA-256: ${second.sflxSha256})`);
  }

  console.log(`[build] Bundled ${first.moduleIds.length} module(s) -> dist/index.js (${first.bundleBuf.length} bytes)`);
  console.log(`[build] Packaged dist/${SFLX_FILENAME} (${first.sflxBuf.length} bytes) [${first.verifiedEntries.join(', ')}]`);
  console.log(`[build] SHA-256: ${first.sflxSha256}`);
  console.log(`[build] Wrote dist/${SFLX_FILENAME}.sha256 and dist/registry-entry.json`);
  if (first.validatedRootRegistry) {
    console.log(`[build] Validated root registry.json (${first.validatedRootRegistry.id}@${first.validatedRootRegistry.version})`);
  }
}

main();
