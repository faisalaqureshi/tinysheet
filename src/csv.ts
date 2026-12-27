function sniff(text: string): string {
  const lines = text.slice(0, 200000).split(/\r\n|\r|\n/).slice(0, 60).filter(l => l.trim());
  let best = 0, delim = ',';
  for (const d of [',', '\t', '|', ';']) {
    const c = lines.map(l => l.split(d).length - 1).sort((a, b) => a - b), m = c[Math.floor(c.length * .6)];
    if (m) { const s = c.filter(x => x >= m).length / c.length * Math.sqrt(Math.min(m, 30)); if (s > best) { best = s; delim = d; } }
  }
  return delim;
}
/** Split CSV, TSV, pipe- or semicolon-separated text into rows. The separator is detected. */
export function toGrid(text: string): string[][] {
  if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1);
  const d = sniff(text), out: string[][] = [];
  let row: string[] = [], s = '', q = false, i = 0;
  for (; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { s += '"'; i++; } else q = false; } else s += c; }
    else if (c === '"' && s === '') q = true;
    else if (c === d) { row.push(s); s = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; if (row.length || s) row.push(s); out.push(row); row = []; s = ''; }
    else if (c !== '\0') s += c;
  }
  if (s || row.length) { row.push(s); out.push(row); }
  return out;
}
