'use strict';

/**
 * Music genre taxonomy, tag canonicalization, stopword/junk filtering,
 * macro-genre family mapping, script detection, and display formatting.
 *
 * Pure, synchronous, zero-dependency, ES2020 compatible (QuickJS-ready).
 */

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Strip Unicode combining diacritical marks from Latin characters while
 * preserving non-Latin scripts (Japanese Kana/Kanji, Korean Hangul, Cyrillic).
 * @param {string} str
 * @returns {string}
 */
function stripLatinDiacritics(str) {
  if (typeof str !== 'string') {
    return '';
  }
  return str.normalize('NFD').replace(/[\u0300-\u036f]/g, '').normalize('NFC');
}

/**
 * Detect dominant writing script in a string (track/artist/album name).
 * @param {string|null|undefined} text
 * @returns {'latin'|'ja'|'ko'|'cyrillic'|'other'|null}
 */
function detectScript(text) {
  if (typeof text !== 'string') {
    return null;
  }
  const s = text.trim();
  if (!s) {
    return null;
  }

  let kana = 0;
  let hangul = 0;
  let cjk = 0;
  let cyrillic = 0;
  let latin = 0;
  let other = 0;

  for (let i = 0; i < s.length; i += 1) {
    const code = s.charCodeAt(i);
    // Hiragana, Katakana, Halfwidth Katakana
    if (
      (code >= 0x3040 && code <= 0x30ff) ||
      (code >= 0x31f0 && code <= 0x31ff) ||
      (code >= 0xff65 && code <= 0xff9f)
    ) {
      kana += 1;
    } else if (
      // Hangul Syllables, Jamo, Compatibility Jamo
      (code >= 0xac00 && code <= 0xd7af) ||
      (code >= 0x1100 && code <= 0x11ff) ||
      (code >= 0x3130 && code <= 0x318f)
    ) {
      hangul += 1;
    } else if (
      // CJK Unified Ideographs + Extension A
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0x3400 && code <= 0x4dbf)
    ) {
      cjk += 1;
    } else if (code >= 0x0400 && code <= 0x052f) {
      cyrillic += 1;
    } else if (
      (code >= 0x0041 && code <= 0x005a) ||
      (code >= 0x0061 && code <= 0x007a) ||
      (code >= 0x00c0 && code <= 0x024f)
    ) {
      latin += 1;
    } else if (code > 0x007f && /\p{L}/u.test(s[i])) {
      other += 1;
    }
  }

  if (kana > 0) {
    return 'ja';
  }
  if (hangul > 0) {
    return 'ko';
  }
  if (cyrillic > 0 && cyrillic >= latin) {
    return 'cyrillic';
  }
  if (cjk > 0 && latin === 0) {
    return 'other';
  }
  if (latin > 0) {
    return 'latin';
  }
  if (cjk > 0 || other > 0) {
    return 'other';
  }
  return null;
}

/**
 * Folksonomy junk, meta-tags, standalone nationalities/demonyms, and
 * non-musical tokens dropped before vectorization and naming.
 */
const STOPWORD_TAGS = new Set([
  // Listening / folksonomy noise
  'seen live',
  'favorites',
  'favourite',
  'favourites',
  'favorite',
  'my top songs',
  'my favorites',
  'my favourites',
  'albums i own',
  'under 2000 listeners',
  'awesome',
  'love',
  'loved',
  'amazing',
  'beautiful',
  'good',
  'great',
  'best',
  'cool',
  'nice',
  'epic',
  'classic',
  'music',
  'all',
  'spotify',
  'deezer',
  'lastfm',
  'last fm',
  'listenbrainz',
  'youtube',
  'tiktok',
  'viral',
  'trending',
  'check out',
  'to check',
  'to listen',
  'want to see',
  'owned',
  'vinyl',
  'cd',
  'mp3',
  'todo',
  'fixme',
  'official',
  'grammy',
  'grammy winner',
  'grammy award',
  'unknown',
  'misc',
  'miscellaneous',
  'various',
  'various artists',
  'other',
  'none',
  'n/a',
  'playlist',
  'radio',
  'single',
  'album',
  'ep',
  'live',
  'remix',
  'cover',
  'covers',
  'male vocalists',
  'female vocalists',
  'male vocalist',
  'female vocalist',
  'vocalist',
  'vocalists',
  'vocals',
  'singer',
  'band',
  'group',
  'boy band',
  'boyband',
  'girl group',
  'girl band',
  'solo',
  'duo',
  'trio',
  'chillout',
  'chill',
  'relax',
  'study',
  'workout',
  'party',
  'summer',
  'winter',
  'night',
  'sad',
  'happy',
  'energetic',
  'upbeat',
  // Nationalities / demonyms / regions / languages (standalone)
  'puerto rican',
  'puerto rico',
  'colombian',
  'colombia',
  'japanese',
  'japan',
  'korean',
  'korea',
  'south korean',
  'south korea',
  'british',
  'uk',
  'english',
  'england',
  'american',
  'usa',
  'us',
  'united states',
  'uruguayan',
  'uruguay',
  'mexican',
  'mexico',
  'argentine',
  'argentinian',
  'argentina',
  'spanish',
  'spain',
  'espanol',
  'en espanol',
  'latin',
  'latino',
  'latina',
  'latin america',
  'latin american',
  'latinoamerica',
  'hispanic',
  'french',
  'france',
  'german',
  'germany',
  'canadian',
  'canada',
  'australian',
  'australia',
  'brazilian',
  'brazil',
  'brasil',
  'chilean',
  'chile',
  'peruvian',
  'peru',
  'venezuelan',
  'venezuela',
  'dominican',
  'dominican republic',
  'cuban',
  'cuba',
  'italian',
  'italy',
  'swedish',
  'sweden',
  'icelandic',
  'iceland',
  'irish',
  'ireland',
  'scottish',
  'scotland',
  'welsh',
  'european',
  'europe',
  'asian',
  'asia',
  'african',
  'africa',
  'worldwide',
  'international',
  'japanese music',
  'korean music',
  'latin music',
  'spanish music',
]);

const STOPWORD_PATTERNS = [
  /^(?:19|20)?\d{2}s?$/,
  /^\d+$/,
  /fire\s+victim/i,
  /^under\s+\d+\s+listeners?$/i,
  /^(?:my\s+)?favou?rites?$/i,
  /^fixme\b/i,
  /\b(?:spotify|deezer|last\.?fm|listenbrainz|mbid|billboard)\b/i,
  /^top\s+\d+\b/i,
  /^(?:seen|heard)\s+(?:live|in)\b/i,
];

/**
 * Canonical tag synonym table (post-diacritic-stripping, lowercase).
 */
const TAG_SYNONYMS = Object.freeze({
  // Latin Urbano
  reggaeton: 'reggaeton',
  regueton: 'reggaeton',
  reggaton: 'reggaeton',
  reggeaton: 'reggaeton',
  'old school reggaeton': 'reggaeton',
  'neo-reggaeton': 'reggaeton',
  'latin trap': 'trap latino',
  'trap latino': 'trap latino',
  'trap en espanol': 'trap latino',
  'spanish trap': 'trap latino',
  'latino trap': 'trap latino',
  'urbano latino': 'urbano latino',
  'latin urban': 'urbano latino',
  'latin urbano': 'urbano latino',
  'urban latino': 'urbano latino',
  'musica urbana': 'urbano latino',
  urbano: 'urbano latino',
  dembow: 'dembow',
  'dembow dominicano': 'dembow',
  perreo: 'perreo',
  neoperreo: 'perreo',
  'neo-perreo': 'perreo',
  'latin r&b': 'latin rnb',
  'latin rnb': 'latin rnb',
  'r&b latino': 'latin rnb',
  'rnb latino': 'latin rnb',
  'r&b en espanol': 'latin rnb',
  'latin hip hop': 'latin hip-hop',
  'latin hip-hop': 'latin hip-hop',
  'hip hop latino': 'latin hip-hop',
  'hip-hop latino': 'latin hip-hop',
  'rap latino': 'latin hip-hop',
  'rap en espanol': 'latin hip-hop',
  'latin rap': 'latin hip-hop',
  'latin pop': 'latin pop',
  'pop latino': 'latin pop',
  'pop en espanol': 'latin pop',
  'spanish pop': 'latin pop',

  // Rock en Espanol / Rock Latino
  'rock en espanol': 'rock en espanol',
  'spanish rock': 'rock en espanol',
  'rock latino': 'rock en espanol',
  'latin rock': 'rock en espanol',
  'rock hispano': 'rock en espanol',
  'rock argentino': 'rock argentino',
  'argentine rock': 'rock argentino',
  'rock nacional': 'rock argentino',
  'rock nacional argentino': 'rock argentino',
  'rock uruguayo': 'rock uruguayo',
  'uruguayan rock': 'rock uruguayo',
  'rock mexicano': 'rock mexicano',
  'mexican rock': 'rock mexicano',
  'rock colombiano': 'rock colombiano',
  'colombian rock': 'rock colombiano',
  'rock chileno': 'rock chileno',
  'chilean rock': 'rock chileno',
  'latin alternative': 'latin alternative',
  'alternativo latino': 'latin alternative',
  'rock alternativo latino': 'latin alternative',
  'rock alternativo en espanol': 'latin alternative',

  // J-Rock / J-Pop / K-Pop
  'j-rock': 'j-rock',
  jrock: 'j-rock',
  'j rock': 'j-rock',
  'japanese rock': 'j-rock',
  'japan rock': 'j-rock',
  'nihon rock': 'j-rock',
  'j-pop': 'j-pop',
  jpop: 'j-pop',
  'j pop': 'j-pop',
  'japanese pop': 'j-pop',
  'japan pop': 'j-pop',
  'k-pop': 'k-pop',
  kpop: 'k-pop',
  'k pop': 'k-pop',
  'korean pop': 'k-pop',
  'korea pop': 'k-pop',
  'k-r&b': 'k-rnb',
  'k-rnb': 'k-rnb',
  krnb: 'k-rnb',
  'korean r&b': 'k-rnb',
  'korean rnb': 'k-rnb',
  'k-hip-hop': 'k-hip-hop',
  'k-hip hop': 'k-hip-hop',
  'k-rap': 'k-hip-hop',
  'korean hip-hop': 'k-hip-hop',
  'korean hip hop': 'k-hip-hop',
  'korean rap': 'k-hip-hop',
  'c-pop': 'c-pop',
  cpop: 'c-pop',
  'chinese pop': 'c-pop',
  'visual kei': 'visual kei',
  'v-kei': 'visual kei',
  'anime rock': 'anime rock',
  anisong: 'anisong',
  'anime song': 'anisong',
  'anime ost': 'anisong',
  anime: 'anisong',
  'city-pop': 'city pop',
  'city pop': 'city pop',

  // Hip-Hop & R&B
  'hip hop': 'hip-hop',
  'hip-hop': 'hip-hop',
  hiphop: 'hip-hop',
  'r&b': 'rnb',
  'r & b': 'rnb',
  rnb: 'rnb',
  'rhythm and blues': 'rnb',
  'contemporary r&b': 'rnb',
  'contemporary rnb': 'rnb',
  'alternative r&b': 'alternative rnb',
  'alternative rnb': 'alternative rnb',
  'alt r&b': 'alternative rnb',
  'alt rnb': 'alternative rnb',
  'neo soul': 'neo-soul',
  'neo-soul': 'neo-soul',
  'boom-bap': 'boom bap',
  'boom bap': 'boom bap',
  'jazz-rap': 'jazz rap',
  'jazz rap': 'jazz rap',
  'jazz hip-hop': 'jazz rap',
  'jazz hip hop': 'jazz rap',
  'lo-fi hip hop': 'lo-fi hip-hop',
  'lo-fi hip-hop': 'lo-fi hip-hop',
  'lofi hip hop': 'lo-fi hip-hop',

  // Rock / Alt / Indie / Punk / Metal
  'alt-rock': 'alternative rock',
  'alt rock': 'alternative rock',
  'alt. rock': 'alternative rock',
  'alternative rock': 'alternative rock',
  'indie-rock': 'indie rock',
  'indie rock': 'indie rock',
  'art-rock': 'art rock',
  'art rock': 'art rock',
  'post-punk': 'post-punk',
  'post punk': 'post-punk',
  postpunk: 'post-punk',
  'post-rock': 'post-rock',
  'post rock': 'post-rock',
  postrock: 'post-rock',
  'post-hardcore': 'post-hardcore',
  'post hardcore': 'post-hardcore',
  'math-rock': 'math rock',
  'math rock': 'math rock',
  'noise-rock': 'noise rock',
  'noise rock': 'noise rock',
  'noise-pop': 'noise pop',
  'noise pop': 'noise pop',
  'dream-pop': 'dream pop',
  'dream pop': 'dream pop',
  dreampop: 'dream pop',
  'prog rock': 'progressive rock',
  'prog-rock': 'progressive rock',
  'progressive rock': 'progressive rock',
  'psych rock': 'psychedelic rock',
  'psychedelic rock': 'psychedelic rock',
  'hard-rock': 'hard rock',
  'hard rock': 'hard rock',
  'classic-rock': 'classic rock',
  'classic rock': 'classic rock',
  'glam-rock': 'glam rock',
  'glam rock': 'glam rock',
  'garage-rock': 'garage rock',
  'garage rock': 'garage rock',
  'punk-rock': 'punk rock',
  'punk rock': 'punk rock',
  'pop-punk': 'pop punk',
  'pop punk': 'pop punk',
  'rock and roll': 'rock and roll',
  'rock & roll': 'rock and roll',
  'rock n roll': 'rock and roll',
  "rock 'n' roll": 'rock and roll',
  'nu-metal': 'nu-metal',
  'nu metal': 'nu-metal',
  numetal: 'nu-metal',
  'heavy-metal': 'heavy metal',
  'heavy metal': 'heavy metal',
  'alt-metal': 'alternative metal',
  'alternative metal': 'alternative metal',

  // Pop / Electronic
  'synth-pop': 'synthpop',
  'synth pop': 'synthpop',
  synthpop: 'synthpop',
  'electro-pop': 'electropop',
  'electro pop': 'electropop',
  electropop: 'electropop',
  'indie-pop': 'indie pop',
  'indie pop': 'indie pop',
  'art-pop': 'art pop',
  'art pop': 'art pop',
  'dance-pop': 'dance-pop',
  'dance pop': 'dance-pop',
  'trip-hop': 'trip-hop',
  'trip hop': 'trip-hop',
  triphop: 'trip-hop',
  'lo-fi': 'lo-fi',
  lofi: 'lo-fi',
  'lo fi': 'lo-fi',
  'drum and bass': 'drum and bass',
  'drum & bass': 'drum and bass',
  'drum n bass': 'drum and bass',
  'd&b': 'drum and bass',
  dnb: 'drum and bass',
  'ambient-techno': 'ambient techno',
  'ambient techno': 'ambient techno',
  'deep-house': 'deep house',
  'deep house': 'deep house',
  'tech-house': 'tech house',
  'tech house': 'tech house',
  electronica: 'electronic',
  'electronic music': 'electronic',

  // Latin Regional & Tropical
  'regional mexican': 'regional mexicano',
  'regional mexicano': 'regional mexicano',
  'musica mexicana': 'regional mexicano',
  'corridos tumbados': 'corridos tumbados',
  corridos: 'corridos',
  norteno: 'norteno',
  sierreno: 'sierreno',
  'bossa-nova': 'bossa nova',
  'bossa nova': 'bossa nova',
  'funk carioca': 'baile funk',
  'baile funk': 'baile funk',
});

/**
 * Broad umbrella tags that are dampened (0.3x) when an entity has at least
 * one specific non-umbrella genre tag, preventing false bridges across
 * unrelated subgenres (e.g. BTS "pop" vs Bad Bunny "pop" vs Radiohead "rock").
 */
const BROAD_UMBRELLA_TAGS = new Set([
  'pop',
  'rock',
  'electronic',
  'hip-hop',
  'alternative',
  'indie',
  'latin',
  'metal',
  'jazz',
  'folk',
  'dance',
  'urban',
  'music',
  'world',
]);

/**
 * Sharp, mutually distinguishing macro-genre families.
 * Intentionally avoids mapping distinct cultural/stylistic scenes (e.g.,
 * k-pop, j-rock, rock en espanol, latin urbano) into generic "pop"/"rock"
 * so unrelated scenes never share a macro bridge.
 */
const MACRO_GENRE_MAP = Object.freeze({
  // Latin Urbano
  reggaeton: ['latin_urbano'],
  'trap latino': ['latin_urbano'],
  'urbano latino': ['latin_urbano'],
  dembow: ['latin_urbano'],
  perreo: ['latin_urbano'],
  'latin rnb': ['latin_urbano'],
  'latin hip-hop': ['latin_urbano'],
  moombahton: ['latin_urbano'],
  cubaton: ['latin_urbano'],
  'reggaeton romantico': ['latin_urbano'],
  'baile funk': ['latin_urbano'],

  // Latin Pop (kept distinct from both reggaeton and k-pop)
  'latin pop': ['latin_pop'],
  'balada': ['latin_pop'],
  'latin ballad': ['latin_pop'],

  // Rock Latino / Rock en Espanol
  'rock en espanol': ['rock_latino'],
  'rock argentino': ['rock_latino'],
  'rock uruguayo': ['rock_latino'],
  'rock mexicano': ['rock_latino'],
  'rock colombiano': ['rock_latino'],
  'rock chileno': ['rock_latino'],
  'latin alternative': ['rock_latino'],
  'ska latino': ['rock_latino'],

  // Alt / Indie / Classic Rock
  'alternative rock': ['alt_indie_rock'],
  'art rock': ['alt_indie_rock'],
  'experimental rock': ['alt_indie_rock'],
  'indie rock': ['alt_indie_rock'],
  shoegaze: ['alt_indie_rock'],
  'dream pop': ['alt_indie_rock'],
  'noise pop': ['alt_indie_rock'],
  'noise rock': ['alt_indie_rock'],
  'post-punk': ['alt_indie_rock'],
  'post-rock': ['alt_indie_rock'],
  britpop: ['alt_indie_rock'],
  grunge: ['alt_indie_rock'],
  'math rock': ['alt_indie_rock'],
  'garage rock': ['alt_indie_rock'],
  'psychedelic rock': ['alt_indie_rock'],
  'progressive rock': ['alt_indie_rock'],
  'classic rock': ['alt_indie_rock'],
  'glam rock': ['alt_indie_rock'],
  'arena rock': ['alt_indie_rock'],
  'hard rock': ['alt_indie_rock'],
  krautrock: ['alt_indie_rock'],
  'stoner rock': ['alt_indie_rock'],
  slowcore: ['alt_indie_rock'],
  'gothic rock': ['alt_indie_rock'],
  'new wave': ['alt_indie_rock'],
  'pop rock': ['alt_indie_rock'],
  'soft rock': ['alt_indie_rock'],
  'rock and roll': ['alt_indie_rock'],
  'comedy rock': ['alt_indie_rock'],
  rock: ['alt_indie_rock'],
  alternative: ['alt_indie_rock'],
  indie: ['alt_indie_rock'],

  // J-Rock
  'j-rock': ['j_rock'],
  'visual kei': ['j_rock'],
  'anime rock': ['j_rock'],
  'japanese indie': ['j_rock'],
  'japanese alternative': ['j_rock'],
  'japanese post-hardcore': ['j_rock'],
  'japanese math rock': ['j_rock'],

  // J-Pop
  'j-pop': ['j_pop'],
  'city pop': ['j_pop'],
  anisong: ['j_pop'],
  'shibuya-kei': ['j_pop'],
  vocaloid: ['j_pop'],
  kayokyoku: ['j_pop'],
  'j-rnb': ['j_pop'],

  // K-Pop
  'k-pop': ['k_pop'],
  'k-rnb': ['k_pop'],
  'k-hip-hop': ['k_pop'],
  'k-indie': ['k_pop'],
  'k-rock': ['k_pop'],
  'korean ballad': ['k_pop'],

  // C-Pop
  'c-pop': ['c_pop'],
  mandopop: ['c_pop'],
  cantopop: ['c_pop'],

  // Hip-Hop
  'hip-hop': ['hip_hop'],
  rap: ['hip_hop'],
  'boom bap': ['hip_hop'],
  'jazz rap': ['hip_hop'],
  trap: ['hip_hop'],
  drill: ['hip_hop'],
  'gangsta rap': ['hip_hop'],
  'conscious hip-hop': ['hip_hop'],
  'cloud rap': ['hip_hop'],
  'experimental hip-hop': ['hip_hop'],
  'abstract hip-hop': ['hip_hop'],
  'southern hip-hop': ['hip_hop'],
  'west coast hip-hop': ['hip_hop'],
  'east coast hip-hop': ['hip_hop'],
  grime: ['hip_hop'],
  'uk hip-hop': ['hip_hop'],
  'lo-fi hip-hop': ['hip_hop'],
  phonk: ['hip_hop'],
  'memphis rap': ['hip_hop'],

  // Electronic
  electronic: ['electronic'],
  idm: ['electronic'],
  'ambient techno': ['electronic'],
  techno: ['electronic'],
  house: ['electronic'],
  'deep house': ['electronic'],
  'tech house': ['electronic'],
  'acid house': ['electronic'],
  'progressive house': ['electronic'],
  trance: ['electronic'],
  'drum and bass': ['electronic'],
  jungle: ['electronic'],
  dubstep: ['electronic'],
  'uk garage': ['electronic'],
  breakbeat: ['electronic'],
  ambient: ['electronic'],
  downtempo: ['electronic'],
  'trip-hop': ['electronic'],
  braindance: ['electronic'],
  glitch: ['electronic'],
  synthwave: ['electronic'],
  vaporwave: ['electronic'],
  edm: ['electronic'],
  electro: ['electronic'],
  industrial: ['electronic'],
  ebm: ['electronic'],
  darkwave: ['electronic'],
  'minimal techno': ['electronic'],
  microhouse: ['electronic'],
  'uk bass': ['electronic'],
  footwork: ['electronic'],
  'future bass': ['electronic'],
  chillwave: ['electronic'],
  'lo-fi': ['electronic'],
  dance: ['electronic'],

  // Pop
  pop: ['pop'],
  'indie pop': ['pop'],
  'art pop': ['pop'],
  synthpop: ['pop'],
  electropop: ['pop'],
  'dance-pop': ['pop'],
  'bedroom pop': ['pop'],
  'chamber pop': ['pop'],
  'baroque pop': ['pop'],
  'power pop': ['pop'],
  hyperpop: ['pop'],
  'sophisti-pop': ['pop'],
  'teen pop': ['pop'],
  'bubblegum pop': ['pop'],

  // Jazz
  jazz: ['jazz'],
  'modal jazz': ['jazz'],
  'cool jazz': ['jazz'],
  bebop: ['jazz'],
  'hard bop': ['jazz'],
  'piano jazz': ['jazz'],
  'post-bop': ['jazz'],
  'free jazz': ['jazz'],
  'avant-garde jazz': ['jazz'],
  'jazz fusion': ['jazz'],
  fusion: ['jazz'],
  'smooth jazz': ['jazz'],
  'acid jazz': ['jazz'],
  'nu jazz': ['jazz'],
  swing: ['jazz'],
  'big band': ['jazz'],
  'vocal jazz': ['jazz'],
  'spiritual jazz': ['jazz'],
  'latin jazz': ['jazz'],
  'soul jazz': ['jazz'],
  'contemporary jazz': ['jazz'],

  // Metal
  metal: ['metal'],
  'heavy metal': ['metal'],
  'thrash metal': ['metal'],
  'death metal': ['metal'],
  'black metal': ['metal'],
  'doom metal': ['metal'],
  'sludge metal': ['metal'],
  'progressive metal': ['metal'],
  'power metal': ['metal'],
  'nu-metal': ['metal'],
  metalcore: ['metal'],
  deathcore: ['metal'],
  djent: ['metal'],
  'symphonic metal': ['metal'],
  'folk metal': ['metal'],
  'gothic metal': ['metal'],
  'groove metal': ['metal'],
  'industrial metal': ['metal'],
  'post-metal': ['metal'],
  grindcore: ['metal'],
  'alternative metal': ['metal'],
  'speed metal': ['metal'],

  // Punk
  punk: ['punk'],
  'punk rock': ['punk'],
  'hardcore punk': ['punk'],
  hardcore: ['punk'],
  'post-hardcore': ['punk'],
  'pop punk': ['punk'],
  'skate punk': ['punk'],
  'ska punk': ['punk'],
  emo: ['punk'],
  'midwest emo': ['punk'],
  screamo: ['punk'],
  'crust punk': ['punk'],
  'garage punk': ['punk'],
  'dance-punk': ['punk'],

  // R&B & Soul
  rnb: ['rnb_soul'],
  'alternative rnb': ['rnb_soul'],
  soul: ['rnb_soul'],
  'neo-soul': ['rnb_soul'],
  funk: ['rnb_soul'],
  motown: ['rnb_soul'],
  'quiet storm': ['rnb_soul'],
  'new jack swing': ['rnb_soul'],
  'psychedelic soul': ['rnb_soul'],
  gospel: ['rnb_soul'],
  disco: ['rnb_soul'],
  boogie: ['rnb_soul'],

  // Latin Tropical
  salsa: ['latin_tropical'],
  bachata: ['latin_tropical'],
  cumbia: ['latin_tropical'],
  merengue: ['latin_tropical'],
  vallenato: ['latin_tropical'],
  tropical: ['latin_tropical'],
  champeta: ['latin_tropical'],
  bolero: ['latin_tropical'],
  'son cubano': ['latin_tropical'],
  timba: ['latin_tropical'],
  mambo: ['latin_tropical'],
  'nueva trova': ['latin_tropical'],
  trova: ['latin_tropical'],
  chicha: ['latin_tropical'],

  // Latin Regional
  'regional mexicano': ['latin_regional'],
  corridos: ['latin_regional'],
  'corridos tumbados': ['latin_regional'],
  banda: ['latin_regional'],
  norteno: ['latin_regional'],
  mariachi: ['latin_regional'],
  ranchera: ['latin_regional'],
  sierreno: ['latin_regional'],
  tejano: ['latin_regional'],
  grupero: ['latin_regional'],

  // Folk & Acoustic
  folk: ['folk_acoustic'],
  'indie folk': ['folk_acoustic'],
  'folk rock': ['folk_acoustic'],
  americana: ['folk_acoustic'],
  'singer-songwriter': ['folk_acoustic'],
  acoustic: ['folk_acoustic'],
  'freak folk': ['folk_acoustic'],
  'chamber folk': ['folk_acoustic'],
  bluegrass: ['folk_acoustic'],
  celtic: ['folk_acoustic'],
  flamenco: ['folk_acoustic'],
  mpb: ['folk_acoustic'],
  'bossa nova': ['folk_acoustic'],
  samba: ['folk_acoustic'],
  'nueva cancion': ['folk_acoustic'],

  // Classical & OST
  classical: ['classical_ost'],
  'contemporary classical': ['classical_ost'],
  'modern classical': ['classical_ost'],
  orchestral: ['classical_ost'],
  baroque: ['classical_ost'],
  opera: ['classical_ost'],
  soundtrack: ['classical_ost'],
  'film score': ['classical_ost'],
  score: ['classical_ost'],
  ost: ['classical_ost'],
  'video game music': ['classical_ost'],
  minimalism: ['classical_ost'],

  // Reggae & Dub
  reggae: ['reggae_dub'],
  dub: ['reggae_dub'],
  ska: ['reggae_dub'],
  rocksteady: ['reggae_dub'],
  dancehall: ['reggae_dub'],
  'roots reggae': ['reggae_dub'],
  'lovers rock': ['reggae_dub'],
  ragga: ['reggae_dub'],

  // Country
  country: ['country'],
  'alt-country': ['country'],
  'country rock': ['country'],
  'outlaw country': ['country'],
  'country pop': ['country'],
  'honky tonk': ['country'],

  // Blues
  blues: ['blues'],
  'blues rock': ['blues'],
  'delta blues': ['blues'],
  'chicago blues': ['blues'],
  'electric blues': ['blues'],
  'acoustic blues': ['blues'],
  'soul blues': ['blues'],
});

const SPECIAL_DISPLAY_TAGS = Object.freeze({
  rnb: 'R&B',
  'r&b': 'R&B',
  'alternative rnb': 'Alternative R&B',
  'latin rnb': 'Latin R&B',
  'k-rnb': 'K-R&B',
  'j-rnb': 'J-R&B',
  'd&b': 'D&B',
  dnb: 'DnB',
  'drum and bass': 'Drum & Bass',
  'rock and roll': 'Rock & Roll',
  edm: 'EDM',
  idm: 'IDM',
  ebm: 'EBM',
  ost: 'OST',
  mpb: 'MPB',
  aor: 'AOR',
  'lo-fi': 'Lo-Fi',
  'lo-fi hip-hop': 'Lo-Fi Hip-Hop',
  'hip-hop': 'Hip-Hop',
  'latin hip-hop': 'Latin Hip-Hop',
  'k-hip-hop': 'K-Hip-Hop',
  'uk hip-hop': 'UK Hip-Hop',
  'trip-hop': 'Trip-Hop',
  'k-pop': 'K-Pop',
  'j-pop': 'J-Pop',
  'j-rock': 'J-Rock',
  'c-pop': 'C-Pop',
  'k-indie': 'K-Indie',
  'k-rock': 'K-Rock',
  'nu-metal': 'Nu-Metal',
  'alt-rock': 'Alt-Rock',
  'alt-country': 'Alt-Country',
  synthpop: 'Synth-Pop',
  'post-punk': 'Post-Punk',
  'post-rock': 'Post-Rock',
  'post-hardcore': 'Post-Hardcore',
  'post-bop': 'Post-Bop',
  'post-metal': 'Post-Metal',
  'neo-soul': 'Neo-Soul',
  'rock en espanol': 'Rock en Español',
  'trap latino': 'Trap Latino',
  'urbano latino': 'Urbano Latino',
  reggaeton: 'Reggaeton',
  'regional mexicano': 'Regional Mexicano',
  norteno: 'Norteño',
  sierreno: 'Sierreño',
  'nueva cancion': 'Nueva Canción',
  'uk garage': 'UK Garage',
  'uk bass': 'UK Bass',
  'dance-pop': 'Dance-Pop',
  'dance-punk': 'Dance-Punk',
  'shibuya-kei': 'Shibuya-Kei',
  'visual kei': 'Visual Kei',
});

const SPECIAL_DISPLAY_WORDS = Object.freeze({
  uk: 'UK',
  us: 'US',
  usa: 'USA',
  nyc: 'NYC',
  edm: 'EDM',
  idm: 'IDM',
  ebm: 'EBM',
  mpb: 'MPB',
  ost: 'OST',
  rnb: 'R&B',
  'r&b': 'R&B',
  'd&b': 'D&B',
  dnb: 'DnB',
  'lo-fi': 'Lo-Fi',
  '&': '&',
});

const LOWERCASE_CONNECTORS = new Set(['en', 'de', 'del', 'la', 'y', 'of', 'and', 'the']);

/**
 * Canonicalize a raw music tag string into a normalized lowercase genre tag,
 * or return `null` if it is empty, unsafe, folksonomy junk, a pure year/decade,
 * or a standalone nationality/demonym.
 *
 * @param {string|null|undefined} rawTag
 * @returns {string|null}
 */
function canonicalizeTag(rawTag) {
  if (typeof rawTag !== 'string') {
    return null;
  }
  let cleaned = stripLatinDiacritics(rawTag)
    .trim()
    .toLowerCase();

  // Strip known feature prefixes if caller passes prefixed token
  if (cleaned.indexOf('genre:') === 0) {
    cleaned = cleaned.slice(6);
  } else if (
    cleaned.indexOf('co:') === 0 ||
    cleaned.indexOf('era:') === 0 ||
    cleaned.indexOf('decade:') === 0 ||
    cleaned.indexOf('macro:') === 0 ||
    cleaned.indexOf('area:') === 0 ||
    cleaned.indexOf('script:') === 0 ||
    cleaned.indexOf('audio:') === 0
  ) {
    return null;
  }

  // Normalize punctuation/separators while keeping Unicode letters/numbers, hyphens, &
  cleaned = cleaned
    .replace(/[_/]+/g, ' ')
    .replace(/[’'`"]/g, '')
    .replace(/\s*&\s*/g, '&')
    .replace(/[^\p{L}\p{N}\s\-&]/gu, ' ')
    .replace(/\s*-\s*/g, '-')
    .replace(/\s+/g, ' ')
    .replace(/^-+|-+$/g, '')
    .trim();

  if (!cleaned || cleaned.length < 2 || cleaned.length > 42 || UNSAFE_KEYS.has(cleaned)) {
    return null;
  }

  // Expand "r&b" spacing back if embedded with words (e.g. "latin r&b")
  cleaned = cleaned.replace(/&/g, (m, offset, str) => {
    const prev = offset > 0 ? str[offset - 1] : '';
    const next = offset + 1 < str.length ? str[offset + 1] : '';
    if ((prev === 'r' && next === 'b') || (prev === 'd' && next === 'b')) {
      return '&';
    }
    return ' & ';
  }).replace(/\s+/g, ' ').trim();

  if (STOPWORD_TAGS.has(cleaned)) {
    return null;
  }
  for (let i = 0; i < STOPWORD_PATTERNS.length; i += 1) {
    if (STOPWORD_PATTERNS[i].test(cleaned)) {
      return null;
    }
  }

  // Map synonyms (check exact form and hyphen-to-space form)
  if (Object.prototype.hasOwnProperty.call(TAG_SYNONYMS, cleaned)) {
    cleaned = TAG_SYNONYMS[cleaned];
  } else {
    const spaced = cleaned.replace(/-/g, ' ');
    if (Object.prototype.hasOwnProperty.call(TAG_SYNONYMS, spaced)) {
      cleaned = TAG_SYNONYMS[spaced];
    }
  }

  if (!cleaned || UNSAFE_KEYS.has(cleaned) || STOPWORD_TAGS.has(cleaned)) {
    return null;
  }
  return cleaned;
}

/**
 * Check if a canonical tag is a broad umbrella genre that should be dampened
 * when more specific subgenre tags are present.
 * @param {string|null|undefined} canonicalTag
 * @returns {boolean}
 */
function isBroadUmbrellaTag(canonicalTag) {
  if (typeof canonicalTag !== 'string' || !canonicalTag) {
    return false;
  }
  return BROAD_UMBRELLA_TAGS.has(canonicalTag);
}

/**
 * Infer macro-genre family keys for a canonical tag.
 * @param {string|null|undefined} canonicalTag
 * @returns {Array<string>}
 */
function getMacroGenres(canonicalTag) {
  if (typeof canonicalTag !== 'string' || !canonicalTag) {
    return [];
  }
  const tag = canonicalTag.trim().toLowerCase();
  if (!tag) {
    return [];
  }
  if (Object.prototype.hasOwnProperty.call(MACRO_GENRE_MAP, tag)) {
    return MACRO_GENRE_MAP[tag].slice();
  }

  // Rule-based fallback for unseen compound subgenre tags
  if (/\b(?:reggaeton|dembow|perreo|urbano)\b/.test(tag)) {
    return ['latin_urbano'];
  }
  if (/\btrap\b/.test(tag) && /\b(?:latin|latino|espanol|spanish)\b/.test(tag)) {
    return ['latin_urbano'];
  }
  if (/\b(?:j-rock|japanese\s+rock|visual\s+kei|anime\s+rock)\b/.test(tag)) {
    return ['j_rock'];
  }
  if (/\b(?:j-pop|japanese\s+pop|anisong|city\s+pop)\b/.test(tag)) {
    return ['j_pop'];
  }
  if (/\b(?:k-pop|k-rnb|k-hip-hop|korean\s+pop|korean\s+rnb|korean\s+hip)\b/.test(tag)) {
    return ['k_pop'];
  }
  if (/\b(?:rock)\b/.test(tag) && /\b(?:espanol|latin|latino|argentin|uruguay|mexic|colomb|chilen)\b/.test(tag)) {
    return ['rock_latino'];
  }
  if (/\b(?:cumbia|salsa|bachata|merengue|vallenato|champeta|tropical|bolero)\b/.test(tag)) {
    return ['latin_tropical'];
  }
  if (/\b(?:corrido|norteno|banda|mariachi|ranchera|sierreno|regional\s+mex)\b/.test(tag)) {
    return ['latin_regional'];
  }
  if (/\bmetal\b|\bmetalcore\b|\bdeathcore\b|\bgrindcore\b/.test(tag)) {
    return ['metal'];
  }
  if (/\bjazz\b|\bbebop\b|\bbop\b/.test(tag)) {
    return ['jazz'];
  }
  if (/\bpunk\b|\bhardcore\b|\bemo\b/.test(tag)) {
    return ['punk'];
  }
  if (/\bhip-hop\b|\brap\b|\btrap\b|\bdrill\b/.test(tag)) {
    return ['hip_hop'];
  }
  if (/\b(?:techno|house|trance|dubstep|electronic|ambient|synthwave|idm|electro|breakbeat|drum and bass)\b/.test(tag)) {
    return ['electronic'];
  }
  if (/\b(?:rnb|r&b|soul|funk|disco)\b/.test(tag)) {
    return ['rnb_soul'];
  }
  if (/\b(?:reggae|dub|ska|dancehall)\b/.test(tag)) {
    return ['reggae_dub'];
  }
  if (/\b(?:blues)\b/.test(tag)) {
    return ['blues'];
  }
  if (/\b(?:country|bluegrass)\b/.test(tag)) {
    return ['country'];
  }
  if (/\b(?:folk|acoustic|flamenco|bossa)\b/.test(tag)) {
    return ['folk_acoustic'];
  }
  if (/\b(?:classical|orchestral|soundtrack|score|opera|ost)\b/.test(tag)) {
    return ['classical_ost'];
  }
  if (/\brock\b|\bshoegaze\b|\bgrunge\b|\bbritpop\b/.test(tag)) {
    return ['alt_indie_rock'];
  }
  if (/\bpop\b/.test(tag)) {
    if (/\b(?:latin|latino|espanol)\b/.test(tag)) {
      return ['latin_pop'];
    }
    return ['pop'];
  }
  return [];
}

/**
 * Check whether a canonical tag is a known musical genre/subgenre.
 * @param {string} canonicalTag
 * @returns {boolean}
 */
function isKnownGenreTag(canonicalTag) {
  if (!canonicalTag) {
    return false;
  }
  return (
    Object.prototype.hasOwnProperty.call(MACRO_GENRE_MAP, canonicalTag) ||
    getMacroGenres(canonicalTag).length > 0
  );
}

/**
 * Check if two canonical tags are a redundant parent/child pair for mix naming
 * (e.g., "rock" + "alternative rock", "pop" + "k-pop", "hip-hop" + "rap").
 * @param {string} tagA
 * @param {string} tagB
 * @returns {boolean}
 */
function isParentChildTagPair(tagA, tagB) {
  if (!tagA || !tagB) {
    return false;
  }
  if (tagA === tagB) {
    return true;
  }
  if ((tagA === 'hip-hop' && tagB === 'rap') || (tagA === 'rap' && tagB === 'hip-hop')) {
    return true;
  }
  const aUmbrella = isBroadUmbrellaTag(tagA);
  const bUmbrella = isBroadUmbrellaTag(tagB);
  if (aUmbrella !== bUmbrella) {
    const umbrella = aUmbrella ? tagA : tagB;
    const specific = aUmbrella ? tagB : tagA;
    // Check substring containment (e.g., "rock" inside "alternative rock", "pop" inside "k-pop")
    if (specific.indexOf(umbrella) !== -1) {
      return true;
    }
    // Same single macro family with one being broad umbrella
    const mU = getMacroGenres(umbrella);
    const mS = getMacroGenres(specific);
    if (mU.length > 0 && mS.length > 0 && mU[0] === mS[0]) {
      return true;
    }
  }
  return false;
}

const SCENE_SPECIFIC_MACROS = new Set([
  'j_rock',
  'j_pop',
  'k_pop',
  'c_pop',
  'rock_latino',
  'latin_urbano',
  'latin_tropical',
  'latin_regional',
  'latin_pop',
]);

const GENERIC_CROSS_SCENE_MACROS = new Set([
  'alt_indie_rock',
  'pop',
  'hip_hop',
  'electronic',
]);

const GENERIC_CROSS_SCENE_TAGS = new Set([
  'alternative rock',
  'pop rock',
  'dance-pop',
  'indie rock',
  'indie pop',
  'soft rock',
  'hard rock',
  'electropop',
  'synthpop',
  'rap',
  'pop',
  'rock',
  'hip-hop',
  'electronic',
  'alternative',
  'indie',
  'dance',
]);

/**
 * Sanitize, canonicalize, provenance-weight, and macro-expand weighted tags.
 *
 * @param {Array|Object|Map|null|undefined} rawTags
 * @param {Object} [options]
 * @param {string} [options.source] - Default source ('musicbrainz' | 'listenbrainz' | 'deezer')
 * @param {boolean} [options.isGenre] - Default isGenre flag for entries lacking one
 * @param {number} [options.umbrellaMultiplier=0.3] - Dampening applied to broad umbrellas when specific genres exist
 * @returns {{ tags: Array<{ name: string, weight: number, isGenre: boolean }>, macros: Array<{ name: string, weight: number }>, hasSpecificGenre: boolean }}
 */
function sanitizeWeightedTags(rawTags, options) {
  const opts = options && typeof options === 'object' ? options : {};
  const umbrellaMultiplier =
    Number.isFinite(opts.umbrellaMultiplier) && opts.umbrellaMultiplier >= 0
      ? opts.umbrellaMultiplier
      : 0.3;

  const byTag = Object.create(null);

  function addRawEntry(rawName, rawWeight, rawCount, entryIsGenre, entrySource) {
    const canonical = canonicalizeTag(rawName);
    if (!canonical) {
      return;
    }

    const source = entrySource || opts.source || '';
    const known = isKnownGenreTag(canonical);

    // Determine provenance weight
    let provenance = 1.0;
    let effectiveIsGenre = false;

    if (entryIsGenre === true || (entryIsGenre === undefined && opts.isGenre === true)) {
      provenance = 1.0;
      effectiveIsGenre = true;
    } else if (source === 'deezer') {
      if (canonical === 'all' || canonical === 'music') {
        return;
      }
      // Deezer labels vast swaths of unrelated music simply "Pop" or "Alternative"
      if (canonical === 'pop' || canonical === 'alternative') {
        provenance = 0.2;
      } else {
        provenance = 0.65;
      }
      effectiveIsGenre = true;
    } else if (entryIsGenre === false || (entryIsGenre === undefined && opts.isGenre === false)) {
      // Raw folksonomy tag: require count >= 2 OR known musical genre/macro
      const countVal = Number.isFinite(rawCount) ? rawCount : 0;
      if (countVal < 2 && !known) {
        return;
      }
      provenance = 0.35;
      effectiveIsGenre = false;
    } else {
      // Unspecified provenance (e.g. plain string array or legacy object)
      if (Number.isFinite(rawCount) && rawWeight === null) {
        if (rawCount < 2 && !known) {
          return;
        }
        provenance = known ? 1.0 : 0.35;
      } else {
        provenance = 1.0;
      }
      effectiveIsGenre = known;
    }

    let baseWeight = 1;
    if (rawWeight !== null && Number.isFinite(rawWeight) && rawWeight > 0) {
      baseWeight = rawWeight;
    } else if (rawCount !== null && Number.isFinite(rawCount) && rawCount > 0) {
      baseWeight = Math.log1p(rawCount);
    }

    const w = baseWeight * provenance;
    if (!Number.isFinite(w) || w <= 0) {
      return;
    }

    if (!byTag[canonical]) {
      byTag[canonical] = {
        name: canonical,
        weight: w,
        isGenre: effectiveIsGenre,
      };
    } else {
      byTag[canonical].weight += w;
      if (effectiveIsGenre) {
        byTag[canonical].isGenre = true;
      }
    }
  }

  if (rawTags instanceof Map) {
    rawTags.forEach((val, key) => {
      const num = Number(val);
      addRawEntry(key, Number.isFinite(num) && num > 0 ? num : 1, null, undefined, '');
    });
  } else if (Array.isArray(rawTags)) {
    for (let i = 0; i < rawTags.length; i += 1) {
      const entry = rawTags[i];
      if (typeof entry === 'string') {
        addRawEntry(entry, 1, null, undefined, '');
      } else if (entry && typeof entry === 'object') {
        const name = entry.name || entry.tag || entry.token || entry.key || '';
        const w =
          Number.isFinite(entry.weight) && entry.weight > 0
            ? entry.weight
            : Number.isFinite(entry.score) && entry.score > 0
            ? entry.score
            : null;
        const cnt =
          Number.isFinite(entry.count) && entry.count > 0 ? entry.count : null;
        addRawEntry(name, w, cnt, entry.isGenre, entry.source || '');
      }
    }
  } else if (rawTags && typeof rawTags === 'object') {
    const keys = Object.keys(rawTags);
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i];
      const num = Number(rawTags[k]);
      addRawEntry(k, Number.isFinite(num) && num > 0 ? num : 1, null, undefined, '');
    }
  }

  const tagNames = Object.keys(byTag);
  if (tagNames.length === 0) {
    return { tags: [], macros: [], hasSpecificGenre: false };
  }

  let hasSpecificGenre = false;
  let hasSceneSpecificGenre = false;
  for (let i = 0; i < tagNames.length; i += 1) {
    const tn = tagNames[i];
    if (!isBroadUmbrellaTag(tn)) {
      hasSpecificGenre = true;
    }
    const fams = getMacroGenres(tn);
    for (let f = 0; f < fams.length; f += 1) {
      if (SCENE_SPECIFIC_MACROS.has(fams[f])) {
        hasSceneSpecificGenre = true;
        break;
      }
    }
  }

  const tags = [];
  const macroMap = Object.create(null);

  for (let i = 0; i < tagNames.length; i += 1) {
    const item = byTag[tagNames[i]];
    const families = getMacroGenres(item.name);
    const isSceneTag = families.some((f) => SCENE_SPECIFIC_MACROS.has(f));

    let multiplier = 1.0;
    if (hasSpecificGenre && isBroadUmbrellaTag(item.name)) {
      multiplier = Math.min(multiplier, umbrellaMultiplier);
    }
    if (hasSceneSpecificGenre) {
      if (isSceneTag) {
        multiplier = 1.5;
      } else if (GENERIC_CROSS_SCENE_TAGS.has(item.name)) {
        multiplier = Math.min(multiplier, 0.22);
      }
    }

    const finalWeight = item.weight * multiplier;
    if (!Number.isFinite(finalWeight) || finalWeight <= 0) {
      continue;
    }
    tags.push({
      name: item.name,
      weight: finalWeight,
      isGenre: item.isGenre,
    });

    for (let m = 0; m < families.length; m += 1) {
      const fam = families[m];
      const macroMult =
        hasSceneSpecificGenre && GENERIC_CROSS_SCENE_MACROS.has(fam) ? 0.12 : 1.0;
      macroMap[fam] = (macroMap[fam] || 0) + finalWeight * macroMult;
    }
  }

  tags.sort((a, b) => {
    if (b.weight !== a.weight) {
      return b.weight - a.weight;
    }
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  });

  const macros = Object.keys(macroMap).map((name) => ({
    name,
    weight: macroMap[name],
  }));
  macros.sort((a, b) => {
    if (b.weight !== a.weight) {
      return b.weight - a.weight;
    }
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  });

  return { tags, macros, hasSpecificGenre };
}

/**
 * Format a canonical (or raw) tag string into a clean UI display label.
 * @param {string|null|undefined} rawTag
 * @returns {string}
 */
function formatDisplayTag(rawTag) {
  if (typeof rawTag !== 'string') {
    return '';
  }
  const stripped = stripLatinDiacritics(rawTag)
    .trim()
    .toLowerCase()
    .replace(/^genre:/, '')
    .replace(/\s+/g, ' ');
  if (!stripped) {
    return '';
  }

  const canonical = Object.prototype.hasOwnProperty.call(TAG_SYNONYMS, stripped)
    ? TAG_SYNONYMS[stripped]
    : stripped;

  if (Object.prototype.hasOwnProperty.call(SPECIAL_DISPLAY_TAGS, canonical)) {
    return SPECIAL_DISPLAY_TAGS[canonical];
  }

  const words = canonical.split(' ');
  const formatted = new Array(words.length);
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i];
    if (Object.prototype.hasOwnProperty.call(SPECIAL_DISPLAY_WORDS, w)) {
      formatted[i] = SPECIAL_DISPLAY_WORDS[w];
    } else if (i > 0 && LOWERCASE_CONNECTORS.has(w)) {
      formatted[i] = w;
    } else if (w.indexOf('-') !== -1) {
      const parts = w.split('-');
      const capParts = parts.map((p) => {
        if (!p) {
          return '';
        }
        if (Object.prototype.hasOwnProperty.call(SPECIAL_DISPLAY_WORDS, p)) {
          return SPECIAL_DISPLAY_WORDS[p];
        }
        return p.charAt(0).toUpperCase() + p.slice(1);
      });
      formatted[i] = capParts.join('-');
    } else {
      formatted[i] = w.charAt(0).toUpperCase() + w.slice(1);
    }
  }
  return formatted.join(' ');
}

module.exports = {
  STOPWORD_TAGS,
  BROAD_UMBRELLA_TAGS,
  TAG_SYNONYMS,
  MACRO_GENRE_MAP,
  stripLatinDiacritics,
  detectScript,
  canonicalizeTag,
  getMacroGenres,
  isBroadUmbrellaTag,
  isKnownGenreTag,
  isParentChildTagPair,
  sanitizeWeightedTags,
  formatDisplayTag,
};
