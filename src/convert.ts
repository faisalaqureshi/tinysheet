// Plain code, no model: labels plus grid in, clean JSON out.
import { parseNumber, NULLS, MON } from './features.js';
import type { CellIssue, Column, ColumnType, Result, Value } from './types.js';

export const [META, HEAD, GROUP, DATA, TOTAL, NOTE] = [0, 1, 2, 3, 4, 5] as const;
const BOOL = new Set(['true', 'false', 'yes', 'no', 'y', 'n']);
const EMAIL = /^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/, URLS = /^https?:\/\/\S+$/i, ZERO = /^0[0-9]+$/;
const PHONE = /^(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?: ?x\d+)?$/;
const DNUM = /^(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})(?:[ T](\d{1,2}:\d{2}(?::\d{2})?(?: ?[AP]M)?).*)?$/i;
const DT1 = new RegExp('^(' + MON + ')\\.? (\\d{1,2}),? (\\d{4})$', 'i'), DT2 = new RegExp('^(\\d{1,2})[ -](' + MON + ')\\.?[ -](\\d{2}|\\d{4})$', 'i');
const M3 = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];
const clean = (s: string | undefined): string => (s || '').replace(/\s+/g, ' ').trim();
const year = (y: number): number => y < 100 ? y + (y < 50 ? 2000 : 1900) : y;
type DateParts = [format: string, a: number, b: number, c: number];
function dateParts(s: string): DateParts | null {
  let m = DNUM.exec(s);
  if (m) {
    const [, a, sep, b, c] = m;
    if (a.length === 4 && c.length <= 2) return [`YYYY${sep}MM${sep}DD`, +a, +b, +c];
    if (a.length <= 2 && (c.length === 2 || c.length === 4)) return [`?${sep}${c.length === 4 ? 'YYYY' : 'YY'}`, +a, +b, +c];
    return null;
  }
  m = DT1.exec(s);
  if (m) return ['Mon D, YYYY', +m[3], M3.indexOf(m[1].slice(0, 3).toLowerCase()) + 1, +m[2]];
  m = DT2.exec(s);
  if (m) return ['D Mon YYYY', year(+m[3]), M3.indexOf(m[2].slice(0, 3).toLowerCase()) + 1, +m[1]];
  return null;
}
function iso([f, a, b, c]: DateParts, dayfirst: boolean): string | null {
  let y: number, m: number, d: number;
  if (f[0] === '?') { [d, m] = dayfirst ? [a, b] : [b, a]; y = year(c); } else [y, m, d] = [a, b, c];
  const dim = [31, y % 4 === 0 && (y % 100 || y % 400 === 0) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (!(m >= 1 && m <= 12 && d >= 1 && d <= dim[m - 1])) return null;
  return `${String(y).padStart(4, '0')}-${String(m).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
}
function kind(s: string): string {
  const low = s.toLowerCase();
  if (low === '' || NULLS.has(low)) return 'null';
  if (ZERO.test(s)) return 'code';
  if (parseNumber(s) !== null) return s.includes('%') ? 'percent' : /[$€£¥₹]/.test(s) ? 'currency' : 'number';
  if (dateParts(s)) return 'date';
  if (BOOL.has(low)) return 'boolean';
  if (EMAIL.test(s)) return 'email';
  if (PHONE.test(s)) return 'phone';
  if (URLS.test(s)) return 'url';
  return 'text';
}
const top = (n: Record<string, number>): string => Object.keys(n).reduce((a, b) => n[b] > n[a] || (n[b] === n[a] && b > a) ? b : a);
type Issue = [index: number, problem: string];
function column(vals: string[]): [Omit<Column, 'name'>, Value[], Issue[]] {
  const ks = vals.map(kind), n: Record<string, number> = {};
  for (const k of ks) if (k !== 'null') n[k] = (n[k] || 0) + 1;
  const tot = Object.values(n).reduce((a, b) => a + b, 0), g = (k: string) => n[k] || 0;
  if (!tot) return [{ type: 'empty' }, vals.map(() => null), []];
  if (g('code') && g('code') + g('number') >= .8 * tot)
    return [{ type: 'id' }, vals.map((v, i) => ks[i] === 'null' ? null : v), ks.flatMap((k, i): Issue[] => ['code', 'number', 'null'].includes(k) ? [] : [[i, 'expected an id']])];
  const numeric = g('number') + g('currency');
  let best = top(n), ok: string[];
  if (numeric >= .8 * tot && numeric >= n[best]) { best = g('currency') > .5 * numeric ? 'currency' : 'number'; ok = ['number', 'currency', 'code']; } else ok = [best];
  if (best === 'text' || (n[best] < .8 * tot && best !== 'number' && best !== 'currency'))
    return [{ type: 'text' }, vals.map((v, i) => v === '' || (ks[i] === 'null' && v.toLowerCase() !== 'x') ? null : v), []];
  const info: Omit<Column, 'name'> = { type: best as ColumnType }, out: Value[] = [], bad: Issue[] = [];
  if (best === 'date') {
    const ps = vals.map((v, i) => ks[i] === 'date' ? dateParts(v) : null), amb = ps.filter((p): p is DateParts => p !== null && p[0][0] === '?');
    const dayfirst = amb.filter(p => p[1] > 12).length > amb.filter(p => p[2] > 12).length, fm: Record<string, number> = {};
    for (const p of ps) if (p) {
      let f = p[0];
      if (f[0] === '?') f = (dayfirst ? `DD${f[1]}MM${f[1]}` : `MM${f[1]}DD${f[1]}`) + f.slice(2);
      fm[f] = (fm[f] || 0) + 1;
    }
    info.format = top(fm);
    if (amb.length && !amb.some(p => p[1] > 12 || p[2] > 12)) info.ambiguous_day_month = true;
    vals.forEach((v, i) => {
      if (ks[i] === 'null') { out.push(null); return; }
      const p = ps[i], d = p ? iso(p, dayfirst) : null;
      if (d === null) bad.push([i, 'expected a date like ' + info.format]);
      out.push(d === null ? v : d);
    });
    return [info, out, bad];
  }
  let ints = true;
  vals.forEach((v, i) => {
    if (ks[i] === 'null') out.push(null);
    else if (!ok.includes(ks[i])) { bad.push([i, `expected ${best === 'email' ? 'an' : 'a'} ${best}`]); out.push(v); }
    else if (['number', 'currency', 'percent'].includes(best)) { const x = parseNumber(v)!; if (!Number.isInteger(x)) ints = false; out.push(x); }
    else out.push(best === 'boolean' ? ['true', 'yes', 'y'].includes(v.toLowerCase()) : v);
  });
  if (best === 'number' && ints) info.type = 'integer';
  return [info, out, bad];
}
function names(rows: string[][], cols: number[]): string[] {
  const parts = new Map(cols.map((c): [number, string[]] => [c, []]));
  rows.forEach((r, k) => {
    const below = (c: number) => rows.slice(k + 1).some(q => clean(q[c]));
    let cur = '', span = false;
    for (const c of cols) {
      let t = clean(r[c]);
      if (t) { cur = t; span = k < rows.length - 1 && below(c); }
      else if (span && below(c)) t = cur;
      else span = false;
      const p = parts.get(c)!;
      if (t && p[p.length - 1] !== t) p.push(t);
    }
  });
  const seen = new Map<string, number>();
  return cols.map((c, i) => {
    const n = parts.get(c)!.join(' ') || `column_${i + 1}`;
    seen.set(n, (seen.get(n) || 0) + 1);
    return seen.get(n) === 1 ? n : `${n}_${seen.get(n)}`;
  });
}
interface Draft { h: number[]; rows: [number, string | null][]; tot: [number, string | null][]; group: string | null }

/** Build the JSON from a grid and one label per row (-1 for blank rows). */
export function convert(grid: string[][], line: number[]): Omit<Result, 'unsure_rows'> {
  const title: string[] = [], notes: string[] = [], tables: Draft[] = [], text = (r: string[]) => clean(r.map(clean).filter(Boolean).join(' '));
  const add = (h: number[]): Draft => { const t: Draft = { h, rows: [], tot: [], group: null }; tables.push(t); return t; };
  let cur: Draft | null = null, pend: number[] = [], prev = -1;
  for (let i = 0; i < line.length; i++) {
    const l = line[i], r = grid[i];
    if (l === -1) continue;
    if (l === HEAD) { pend.push(i); continue; }
    if (pend.length) {
      const same = cur && pend.map(k => text(grid[k])).join('\n') === cur.h.map(k => text(grid[k])).join('\n');
      if (cur && !same && !cur.rows.length && !cur.tot.length) cur.h = cur.h.concat(pend);
      else if (!same) cur = add(pend);
      pend = [];
    }
    if (l === META) title.push(text(r));
    else if (l === NOTE) notes.push(text(r));
    else {
      const t: Draft = cur ?? add([]);
      cur = t;
      if (l === GROUP) t.group = text(r);
      else if (l === DATA) t.rows.push([i, t.group]);
      // a grand total, or a total right after a subtotal, belongs to the whole table
      else t.tot.push([i, prev === TOTAL || /\b(?:grand|overall)\b/i.test(text(r)) ? null : t.group]);
    }
    prev = l;
  }
  if (pend.length) add(pend);
  return {
    title, tables: tables.map(t => {
      const rows = t.rows.map(([i]) => grid[i]), all = [...rows, ...t.h.map(i => grid[i]), ...t.tot.map(([i]) => grid[i])];
      const w = all.reduce((m, r) => Math.max(m, r.length), 0), cols: number[] = [];
      for (let c = 0; c < w; c++) if (all.some(r => (r[c] || '').trim())) cols.push(c);
      const nm = names(t.h.map(i => grid[i]), cols), issues: CellIssue[] = [];
      const res = cols.map((c, q): [Column, Value[]] => {
        const v = rows.map(r => clean(r[c])), [a, x, bad] = column(v);
        for (const [i, why] of bad) issues.push({ row: t.rows[i][0] + 1, column: nm[q], value: v[i], problem: why });
        return [{ name: nm[q], ...a }, x];
      });
      issues.sort((a, b) => a.row - b.row);
      const grouped = t.rows.some(r => r[1]) && !nm.includes('group');
      return {
        header_rows: t.h.map(i => i + 1), columns: res.map(r => r[0]),
        rows: t.rows.map(([, g], k) => Object.fromEntries([...(grouped ? [['group', g]] : []), ...res.map((r, q) => [nm[q], r[1][k]])])),
        totals: t.tot.map(([i, g]) => Object.fromEntries([...(g ? [['group', g]] : []), ...cols.flatMap((c, q) => { const s = clean(grid[i][c]), x = parseNumber(s); return s ? [[nm[q], x === null ? s : x]] : []; })])),
        issues
      };
    }), notes
  };
}
