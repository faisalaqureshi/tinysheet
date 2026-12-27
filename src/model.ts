// The network: each cell looks along its row and its column, then each row gets a label.
import { featurize, rowFeatures, NF, NW, RF } from './features.js';
import { MODEL_BASE64 } from './model-data.js';

type Weights = Record<string, Float32Array>;
const NH = 2048, WR = 96, WC = 32, ST = 48, K = 5;
let loaded: Weights | null = null;

/** Unpack the 8-bit weights once, on first use. */
function weights(): Weights {
  if (loaded) return loaded;
  const bin = Uint8Array.from(atob(MODEL_BASE64), c => c.charCodeAt(0)), dv = new DataView(bin.buffer);
  const n = dv.getUint32(0, true), P: Weights = {};
  let o = 4 + n;
  const f32 = (k: number) => { const a = new Float32Array(bin.buffer.slice(o, o + 4 * k)); o += 4 * k; return a; };
  const head: { name: string; shape: number[] }[] = JSON.parse(new TextDecoder().decode(bin.subarray(4, 4 + n)));
  for (const { name, shape } of head) {
    if (shape.length === 1) { P[name] = f32(shape[0]); continue; }
    const [r, c] = shape, s = f32(c), q = new Int8Array(bin.buffer, o, r * c), w = new Float32Array(r * c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) w[i * c + j] = q[i * c + j] * s[j];
    o += r * c;
    o += (4 - o % 4) % 4;
    P[name] = w;
  }
  return loaded = P;
}

// out = x @ w + b, for one vector
function dense(x: Float32Array, xo: number, n: number, w: Float32Array, b: Float32Array, m: number, out: Float32Array, oo: number): void {
  for (let j = 0; j < m; j++) out[oo + j] = b[j];
  for (let i = 0; i < n; i++) {
    const v = x[xo + i];
    if (v === 0) continue;
    for (let j = 0, p = i * m; j < m; j++, p++) out[oo + j] += v * w[p];
  }
}
function norm(x: Float32Array, o: number, n: number, s: Float32Array): void {
  let q = 0;
  for (let i = 0; i < n; i++) q += x[o + i] * x[o + i];
  q = 1 / Math.sqrt(q / n + 1e-3);
  for (let i = 0; i < n; i++) x[o + i] *= s[i] * q;
}
// depthwise convolution down the rows; x is R x (C*D)
function conv(x: Float32Array, R: number, C: number, D: number, w: Float32Array, d: number): Float32Array {
  const out = new Float32Array(x.length), S = C * D;
  for (let k = 0; k < K; k++) {
    const s = (k - 2) * d;
    for (let i = Math.max(0, -s); i < Math.min(R, R - s); i++)
      for (let c = 0, a = i * S, b = (i + s) * S; c < C; c++) for (let j = 0; j < D; j++) out[a++] += x[b++] * w[k * D + j];
  }
  return out;
}
function forward(P: Weights, F: Float32Array, W: Int16Array, RFt: Float32Array, R: number, C: number, padded: boolean): Float32Array {
  const D = P.in_b.length, RW = P.r_b.length, E = P.emb.length / NH, N = R * C;
  const ne = new Uint8Array(N), cn = new Float32Array(C), rn = new Float32Array(R);
  for (let i = 0; i < N; i++) if (F[i * NF] > 0) { ne[i] = 1; cn[i % C]++; rn[(i / C) | 0]++; }
  let x = new Float32Array(N * D);
  const v = new Float32Array(NF + E + 2);
  for (let i = 0; i < N; i++) {
    v.set(F.subarray(i * NF, i * NF + NF));
    let n = 0;
    v.fill(0, NF, NF + E);
    for (let k = 0; k < NW; k++) { const w = W[i * NW + k]; if (w > 0) { n++; for (let e = 0; e < E; e++) v[NF + e] += P.emb[w * E + e]; } }
    if (n > 1) for (let e = 0; e < E; e++) v[NF + e] /= n;
    v[NF + E] = +(i % C === 0); v[NF + E + 1] = Math.log1p(i % C) / 3;
    dense(v, 0, v.length, P.in_w, P.in_b, D, x, i * D);
    for (let j = i * D; j < i * D + D; j++) if (x[j] < 0) x[j] = 0;
  }
  const pools = () => {
    const rm = new Float32Array(R * D), rx = new Float32Array(R * D).fill(padded ? 0 : -Infinity), cm = new Float32Array(C * D);
    for (let i = 0; i < R; i++) for (let c = 0; c < C; c++) {
      const p = i * C + c;
      for (let j = 0; j < D; j++) {
        const z = ne[p] ? x[p * D + j] : 0;
        rm[i * D + j] += z; cm[c * D + j] += z;
        if (z > rx[i * D + j]) rx[i * D + j] = z;
      }
    }
    for (let i = 0; i < R; i++) for (let j = 0; j < D; j++) rm[i * D + j] /= Math.max(1, rn[i]);
    for (let c = 0; c < C; c++) for (let j = 0; j < D; j++) cm[c * D + j] /= Math.max(1, cn[c]);
    return { rm, rx, cm };
  };
  const z = new Float32Array(5 * D), y = new Float32Array(D);
  [1, 2, 4].forEach((d, b) => {
    const { rm, rx, cm } = pools(), cv = conv(x, R, C, D, P['c' + b], d);
    for (let i = 0; i < R; i++) for (let c = 0; c < C; c++) {
      const p = (i * C + c) * D;
      z.set(x.subarray(p, p + D)); z.set(rm.subarray(i * D, i * D + D), D); z.set(rx.subarray(i * D, i * D + D), 2 * D);
      z.set(cm.subarray(c * D, c * D + D), 3 * D); z.set(cv.subarray(p, p + D), 4 * D);
      dense(z, 0, 5 * D, P[`m${b}_w`], P[`m${b}_b`], D, y, 0);
      for (let j = 0; j < D; j++) if (y[j] > 0) x[p + j] += y[j];
      norm(x, p, D, P['n' + b]);
    }
  });
  const { rm, rx } = pools();
  let r = new Float32Array(R * RW);
  const q = new Float32Array(3 * D + RF), t = new Float32Array(RW), h = new Float32Array(RW);
  for (let i = 0; i < R; i++) {
    q.set(rm.subarray(i * D, i * D + D)); q.set(rx.subarray(i * D, i * D + D), D);
    q.set(x.subarray(i * C * D, i * C * D + D), 2 * D); q.set(RFt.subarray(i * RF, i * RF + RF), 3 * D);
    dense(q, 0, q.length, P.r_w, P.r_b, RW, r, i * RW);
    for (let j = i * RW; j < i * RW + RW; j++) if (r[j] < 0) r[j] = 0;
  }
  [1, 2, 4].forEach((d, b) => {
    const cv = conv(r, R, 1, RW, P['rc' + b], d);
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < RW; j++) h[j] = r[i * RW + j] + cv[i * RW + j];
      dense(h, 0, RW, P[`rm${b}_w`], P[`rm${b}_b`], RW, t, 0);
      for (let j = 0; j < RW; j++) if (t[j] > 0) r[i * RW + j] += t[j];
      norm(r, i * RW, RW, P['rn' + b]);
    }
  });
  const lo = new Float32Array(R * 6);
  for (let i = 0; i < R; i++) dense(r, i * RW, RW, P.lo_w, P.lo_b, 6, lo, i * 6);
  return lo;
}
/** Label every row. -1 means the row is blank. */
export function labelRows(grid: string[][]): { labels: number[]; confidence: number[] } {
  const P = weights();
  const A = featurize(grid, 256), { o: RFt, cnt } = rowFeatures(A), R = A.R, C = Math.min(A.C, WC);
  const copy = (out: Float32Array | Int16Array, s: number, e: number, M: Float32Array | Int16Array, n: number) => {
    for (let i = s; i < e; i++) out.set(M.subarray(i * A.C * n, (i * A.C + C) * n), (i - s) * C * n);
  };
  const lo = new Float32Array(R * 6), starts: number[] = [];
  if (R <= WR) starts.push(0); else { for (let s = 0; s < R - WR; s += ST) starts.push(s); starts.push(R - WR); }
  let odd: Uint8Array | null = null;
  if (R > 600) { // long uniform stretches skip the model
    const sig: string[] = [], n = new Map<string, number>();
    odd = new Uint8Array(R);
    for (let i = 0; i < R; i++) {
      let s = '', c = 0;
      for (let j = 0; j < C; j++) {
        const p = (i * A.C + j) * NF;
        s += A.F[p] > 0 ? (A.F[p + 1] > 0 ? 'n' : 't') : '.';
        if (A.F[p] > 0) c++;
        if (A.F[p + 25] > 0) odd[i] = 1;
      }
      if (c === 1) odd[i] = 1;
      sig.push(s); n.set(s, (n.get(s) || 0) + 1);
      lo[i * 6 + 3] = 5;
    }
    for (let i = 0; i < R; i++) if (n.get(sig[i])! < .01 * R) odd[i] = 1;
  }
  for (const s of starts) {
    const e = Math.min(R, s + WR), a = s === 0 ? s : s + (WR - ST) / 2;
    if (odd && s > 240 && e < R - 144 && !odd.subarray(a, Math.min(R, a + ST)).some(Boolean)) continue;
    const f = new Float32Array((e - s) * C * NF), w = new Int16Array((e - s) * C * NW);
    copy(f, s, e, A.F, NF);
    copy(w, s, e, A.W, NW);
    const y = forward(P, f, w, RFt.subarray(s * RF, e * RF), e - s, C, C < WC);
    lo.set(y.subarray((a - s) * 6), a * 6);
  }
  const labels: number[] = [], confidence: number[] = [];
  for (let i = 0; i < R; i++) {
    const l = lo.subarray(i * 6, i * 6 + 6), m = Math.max(...l);
    labels.push(cnt[i] ? l.indexOf(m) : -1);
    confidence.push(1 / l.reduce((q, x) => q + Math.exp(x - m), 0));
  }
  return { labels, confidence };
}
