"""The model in plain numpy. Weights are 8-bit; the file is model.bin."""
import json, os, struct
import numpy as np
from .feats import featurize, rowfeats

WR, WC, ST, K = 96, 32, 48, 5
_P = None


def load(path=None):
    global _P
    if _P is None or path:
        b = open(path or os.path.join(os.path.dirname(__file__), 'model.bin'), 'rb').read()
        n = struct.unpack('<I', b[:4])[0]
        P = {}
        o = 4 + n
        for t in json.loads(b[4:4 + n]):
            sh = t['shape']
            if len(sh) == 2:
                s = np.frombuffer(b, '<f4', sh[1], o)
                o += 4 * sh[1]
                q = np.frombuffer(b, 'i1', sh[0] * sh[1], o).reshape(sh)
                o += sh[0] * sh[1]
                o += -o % 4
                P[t['name']] = q.astype(np.float32) * s
            else:
                P[t['name']] = np.frombuffer(b, '<f4', sh[0], o)
                o += 4 * sh[0]
        _P = P
    return _P


def save(P, path):
    head, body = [], b''
    for k in sorted(P):
        v = np.asarray(P[k], np.float32)
        head.append({'name': k, 'shape': list(v.shape)})
        if v.ndim == 2:
            s = np.maximum(np.abs(v).max(0), 1e-8) / 127
            q = np.round(v / s).astype(np.int8).tobytes()
            body += s.astype('<f4').tobytes() + q
            body += b'\0' * (-len(body) % 4)
        else:
            body += v.astype('<f4').tobytes()
    h = json.dumps(head, separators=(',', ':')).encode()
    h += b' ' * (-len(h) % 4)
    open(path, 'wb').write(struct.pack('<I', len(h)) + h + body)


def _norm(x, s):
    return x * s / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-3)


def _conv(x, w, d):
    R = x.shape[0]
    out = np.zeros_like(x)
    for k in range(K):
        o = (k - K // 2) * d
        if o == 0:
            out += x * w[k]
        elif 0 < o < R:
            out[:-o] += x[o:] * w[k]
        elif o < 0 and -o < R:
            out[-o:] += x[:o] * w[k]
    return out


def forward(P, F, W, RFt):
    R, C = F.shape[:2]
    ne = (F[..., :1] > 0).astype(np.float32)
    wm = (W > 0)[..., None]
    e = (P['emb'][W] * wm).sum(-2) / np.maximum(1, wm.sum(-2))
    ci = np.arange(C, dtype=np.float32)
    pos = np.broadcast_to(np.stack([ci == 0, np.log1p(ci) / 3], -1), (R, C, 2))
    x = np.maximum(0, np.concatenate([F, e, pos], -1).astype(np.float32) @ P['in_w'] + P['in_b'])
    cn = np.maximum(1, ne.sum(0, keepdims=True))
    rn = np.maximum(1, ne.sum(1, keepdims=True))
    big = lambda a: np.broadcast_to(a, x.shape)
    # training pads every sheet to 32 columns, so an empty slot counts as 0 in the row maximum
    pad = C < WC
    rmax = lambda x: np.maximum((x * ne).max(1, keepdims=True), 0) if pad else (x * ne).max(1, keepdims=True)
    for b, d in enumerate((1, 2, 4)):
        z = np.concatenate([x, big((x * ne).sum(1, keepdims=True) / rn), big(rmax(x)), big((x * ne).sum(0, keepdims=True) / cn), _conv(x, P[f'c{b}'], d)], -1)
        x = _norm(x + np.maximum(0, z @ P[f'm{b}_w'] + P[f'm{b}_b']), P[f'n{b}'])
    r = np.maximum(0, np.concatenate([(x * ne).sum(1) / rn[:, 0], rmax(x)[:, 0], x[:, 0], RFt], -1) @ P['r_w'] + P['r_b'])
    for b, d in enumerate((1, 2, 4)):
        r = _norm(r + np.maximum(0, (r + _conv(r, P[f'rc{b}'], d)) @ P[f'rm{b}_w'] + P[f'rm{b}_b']), P[f'rn{b}'])
    lo = r @ P['lo_w'] + P['lo_b']
    co = np.concatenate([x, np.broadcast_to(r[:, None], (R, C, r.shape[1]))], -1) @ P['co_w'] + P['co_b']
    return lo, co


def unusual(F):
    """Rows whose shape is rare in this sheet, or that mention a total. Long uniform stretches skip the model."""
    ne = F[..., 0] > 0
    nu = F[..., 1] > 0
    sig = [(a.tobytes(), b.tobytes()) for a, b in zip(ne, nu)]
    n = {}
    for s in sig:
        n[s] = n.get(s, 0) + 1
    lim = .01 * len(sig)
    return np.array([n[s] < lim for s in sig]) | (F[..., 25] > 0).any(1) | (ne.sum(1) == 1)


def label(grid, fast=True):
    """-> row labels (-1 = blank) and confidence per row"""
    P = load()
    F, W = featurize(grid, 256)
    F = F.astype(np.float32)
    RFt = rowfeats(F)
    F, W = F[:, :WC], W[:, :WC]
    R = len(grid)
    lo = np.zeros((R, 6), np.float32)
    starts = [0] if R <= WR else list(range(0, R - WR, ST)) + [R - WR]
    odd = unusual(F) if fast and R > 600 else None
    if odd is not None:
        lo[:, 3] = 5.
    for s in starts:
        e = min(R, s + WR)
        a = s if s == 0 else s + (WR - ST) // 2
        if odd is not None and 240 < s and e < R - 144 and not odd[a:min(R, a + ST)].any():
            continue
        lo[a:e] = forward(P, F[s:e], W[s:e], RFt[s:e])[0][a - s:]
    p = np.exp(lo - lo.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = p.argmax(1)
    y[RFt[:, 0] == 0] = -1
    return y.tolist(), p.max(1).tolist()
