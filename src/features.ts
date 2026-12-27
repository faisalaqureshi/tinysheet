// Turns every cell into 36 numbers and up to 8 hashed words.
const NF = 36, NH = 2048, NW = 8, RF = 8;
const MON = 'jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|august|september|october|november|december';
const NUM = /^\(?[-+–−]?\s?[$€£¥₹]?\s?[-+–−]?(\d{1,3}(?:[, ]\d{3})+|\d+)?(\.\d*)?(?:[eE][-+]?\d+)?\s?%?\)?$/;
const D1 = /^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T]\d{1,2}:\d{2}.*)?$/;
const D2 = new RegExp('^(?:\\d{1,2}[ -])?(?:' + MON + ')\\.?(?:[ -]?\\d{1,2})?,?(?:[ -]?\\d{2,4})?$', 'i');
const AGG = /\b(?:sub-?total|total|totals|sum|average|avg|mean|median|overall|all|grand|net|percent|percentage)\b/i;
const TOT = /^[^a-z0-9]*(?:sub-?total|total|grand total|sum|average|all )/i;
const NOTES = /^\s*(?:notes?\b|sources?\b|footnote|\*|†|\\?\d{1,2}[ /)]|[a-z][ /)]|\(?see |data (?:are|is|from)|includes?\b|excludes?\b|prepared by|copyright|©|http|\[)/i;
const TITLE = /^\s*(?:table|figure|exhibit|schedule|appendix|report|summary|list)\b/i;
const NULLS = new Set(['-', '--', '---', 'n/a', 'na', '(na)', '.', '..', '...', '…', 'nan', 'null', 'none', '(x)', 'x', '*', '(z)', '(d)', '(s)', '#n/a', '–', '—', 'tbd', 'unknown']);
const FOOT = /(?:\\\d+|\*+|[a-z)]\d)$/;
export { NULLS, MON, NF, NW, RF };
const enc = new TextEncoder();

function fnv(s: string): number {
  let h = 2166136261;
  for (const b of enc.encode(s)) h = Math.imul(h ^ b, 16777619) >>> 0;
  return h;
}
/** Read a number out of text such as "$1,204.50" or "(12.5%)". Returns null if it isn't one. */
export function parseNumber(s: string): number | null {
  if (!s || !NUM.test(s) || !/[0-9]/.test(s)) return null;
  const head = s.split(/[eE]/)[0];
  const neg = s[0] === '(' || head.includes('-') || s.includes('–') || s.includes('−');
  const t = s.replace(/[^0-9.eE+\-]/g, '').replace(/^[-+]+/, '');
  if (!/^(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(t)) return null;
  const v = Number(t);
  if (!Number.isFinite(v)) return null;
  return neg ? -v : v;
}
interface CellFeatures { f: Float32Array; w: Int16Array; v: number | null }
let cache = new Map<string, CellFeatures>();
function cell(raw: string): CellFeatures {
  let c = cache.get(raw);
  if (c) return c;
  const f = new Float32Array(NF), w = new Int16Array(NW);
  let s = raw.trim(), v: number | null = null;
  if (s) {
    s = s.slice(0, 240);
    const n = s.length, low = s.toLowerCase();
    v = parseNumber(s);
    let dg = 0, al = 0, up = 0;
    for (const ch of s) {
      if (ch >= '0' && ch <= '9') dg++;
      const l = ch.toLowerCase();
      if (l !== ch.toUpperCase()) al++;
      if (l !== ch) up++;
    }
    f[0] = 1;
    if (v !== null) {
      const int = v === Math.floor(v);
      f[1] = 1; f[2] = +/[$€£¥₹]/.test(s); f[3] = +s.includes('%'); f[4] = +int;
      f[5] = +(int && v >= 1800 && v <= 2100 && !s.includes(',')); f[6] = +(v < 0);
      f[7] = Math.min(Math.log10(1 + Math.abs(v)) / 6, 2); f[8] = +s.includes(','); f[9] = +(v === 0);
    }
    const last = s[n - 1];
    f[10] = +(D1.test(s) || D2.test(s));
    f[11] = Math.log(1 + n) / 5; f[12] = Math.log(1 + s.trim().split(/\s+/).length) / 3;
    f[13] = dg / n; f[14] = al / n; f[15] = al ? up / al : 0;
    f[16] = +(s[0].toLowerCase() !== s[0]); f[17] = +(s[0] >= '0' && s[0] <= '9'); f[18] = +(al > 1 && up === al);
    f[19] = +(last === ':'); f[20] = +(last === '.'); f[21] = +(s[0] === '(' || s[0] === '[');
    f[22] = +s.includes('_'); f[23] = +/[\n\r]/.test(s);
    f[24] = +AGG.test(s); f[25] = +TOT.test(s); f[26] = +NOTES.test(s); f[27] = +TITLE.test(s);
    f[28] = +NULLS.has(low); f[29] = +FOOT.test(s); f[30] = +(n > 60);
    f[31] = Math.min(raw.length - raw.trimStart().length, 10) / 10;
    (low.match(/[a-z]+|[0-9]+/g) || []).slice(0, NW).forEach((x, i) => {
      w[i] = 1 + fnv(x[0] >= '0' && x[0] <= '9' ? '0'.repeat(Math.min(x.length, 6)) : x) % (NH - 1);
    });
  }
  c = { f, w, v };
  if (cache.size > 2e5) cache = new Map();
  cache.set(raw, c);
  return c;
}
export interface SheetFeatures { F: Float32Array; W: Int16Array; R: number; C: number }

export function featurize(grid: string[][], maxc: number): SheetFeatures {
  const R = grid.length, C = Math.max(1, Math.min(maxc, grid.reduce((m, r) => Math.max(m, r.length), 1)));
  const F = new Float32Array(R * C * NF), W = new Int16Array(R * C * NW), V = new Float64Array(R * C).fill(NaN);
  for (let i = 0; i < R; i++) for (let j = 0; j < Math.min(C, grid[i].length); j++) {
    if (!grid[i][j]) continue;
    const c = cell(grid[i][j]), o = i * C + j;
    if (c.f[0]) { F.set(c.f, o * NF); W.set(c.w, o * NW); }
    if (c.v !== null) V[o] = c.v;
  }
  // does this cell equal a running sum of its neighbours?
  const hit = (i: number, j: number, di: number, dj: number): number => {
    const z = V[i * C + j];
    if (!(Math.abs(z) > 1e-9)) return 0;
    let S = 0, n = 0;
    for (let k = 1; k <= 48; k++) {
      const a = i + di * k, b = j + dj * k;
      if (a < 0 || b < 0 || a >= R || b >= C) break;
      const v = V[a * C + b];
      if (v !== v) continue;
      S += v; n++;
      if (n >= 2 && Math.abs(S - z) <= 2e-3 * Math.abs(z)) return 1;
    }
    return 0;
  };
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
    if (V[i * C + j] !== V[i * C + j]) continue;
    const o = (i * C + j) * NF;
    F[o + 32] = hit(i, j, -1, 0); F[o + 33] = hit(i, j, 1, 0);
    F[o + 34] = hit(i, j, 0, -1); F[o + 35] = hit(i, j, 0, 1);
  }
  return { F, W, R, C };
}
/** Where each row sits in the sheet and how full it is. */
export function rowFeatures({ F, R, C }: SheetFeatures) {
  const o = new Float32Array(R * RF), cnt = new Int32Array(R), first = new Int32Array(R), used = new Uint8Array(C);
  let a = -1, b = R - 1;
  for (let i = 0; i < R; i++) {
    first[i] = -1;
    for (let j = 0; j < C; j++) if (F[(i * C + j) * NF] > 0) { cnt[i]++; used[j] = 1; if (first[i] < 0) first[i] = j; }
    if (cnt[i]) { if (a < 0) a = i; b = i; }
  }
  if (a < 0) a = 0;
  const nc = Math.max(1, used.reduce((x, y) => x + y, 0));
  for (let i = 0; i < R; i++) o.set([+(cnt[i] > 0), Math.log1p(Math.max(0, i - a)) / 5, Math.log1p(Math.max(0, b - i)) / 5, (i - a) / Math.max(1, b - a), cnt[i] / nc, (cnt[i] ? first[i] : 0) / C, +(cnt[i] === 1), Math.log1p(nc) / 4], i * RF);
  return { o, cnt };
}
