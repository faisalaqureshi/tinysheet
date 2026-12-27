"""Cell features. Mirrored line for line in the browser version (feats.js)."""
import re, math, numpy as np
from functools import lru_cache

CUR = '$€£¥₹'
NUM = re.compile(r'^\(?[-+–−]?\s?[$€£¥₹]?\s?[-+–−]?(\d{1,3}(?:[, ]\d{3})+|\d+)?(\.\d*)?(?:[eE][-+]?\d+)?\s?%?\)?$')
MON = 'jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|august|september|october|november|december'
D1 = re.compile(r'^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T]\d{1,2}:\d{2}.*)?$')
D2 = re.compile(r'^(?:\d{1,2}[ -])?(?:' + MON + r')\.?(?:[ -]?\d{1,2})?,?(?:[ -]?\d{2,4})?$', re.I)
AGG = re.compile(r'\b(?:sub-?total|total|totals|sum|average|avg|mean|median|overall|all|grand|net|percent|percentage)\b', re.I)
TOT = re.compile(r'^[^a-z0-9]*(?:sub-?total|total|grand total|sum|average|all )', re.I)
NOTE = re.compile(r'^\s*(?:notes?\b|sources?\b|footnote|\*|†|\\?\d{1,2}[ /)]|[a-z][ /)]|\(?see |data (?:are|is|from)|includes?\b|excludes?\b|prepared by|copyright|©|http|\[)', re.I)
TITLE = re.compile(r'^\s*(?:table|figure|exhibit|schedule|appendix|report|summary|list)\b', re.I)
NULL = {'-', '--', '---', 'n/a', 'na', '(na)', '.', '..', '...', '…', 'nan', 'null', 'none', '(x)', 'x', '*', '(z)', '(d)', '(s)', '#n/a', '–', '—', 'tbd', 'unknown'}
FOOT = re.compile(r'(?:\\\d+|\*+|[a-z)]\d)$')
WORD = re.compile(r'[a-z]+|[0-9]+')
NF = 36
NH = 2048
NW = 8


def fnv(s):
    h = 2166136261
    for b in s.encode('utf-8'):
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h


def parse(s):
    if not s or not NUM.match(s) or not any('0' <= c <= '9' for c in s):
        return None
    head = re.split('[eE]', s)[0]
    neg = s[0] == '(' or '-' in head or '–' in s or '−' in s
    t = re.sub(r'[^0-9.eE+\-]', '', s)
    t = re.sub(r'^[-+]+', '', t)
    try:
        v = float(t)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return -v if neg else v


@lru_cache(300000)
def cell(raw):
    """-> (features, word ids, numeric value or None)"""
    f = [0.] * NF
    s = raw.strip()
    if not s:
        return tuple(f), (0,) * NW, None
    s = s[:240]
    n = len(s)
    v = parse(s)
    low = s.lower()
    dg = sum('0' <= c <= '9' for c in s)
    al = sum(c.lower() != c.upper() for c in s)
    up = sum(c.lower() != c for c in s)
    ws = len(s.split())
    f[0] = 1
    if v is not None:
        isint = v == math.floor(v)
        f[1] = 1
        f[2] = float(any(c in CUR for c in s))
        f[3] = float('%' in s)
        f[4] = float(isint)
        f[5] = float(isint and 1800 <= v <= 2100 and ',' not in s)
        f[6] = float(v < 0)
        f[7] = min(math.log10(1 + abs(v)) / 6, 2)
        f[8] = float(',' in s)
        f[9] = float(v == 0)
    f[10] = float(bool(D1.match(s) or D2.match(s)))
    f[11] = math.log(1 + n) / 5
    f[12] = math.log(1 + ws) / 3
    f[13] = dg / n
    f[14] = al / n
    f[15] = up / al if al else 0.
    f[16] = float(s[0].lower() != s[0])
    f[17] = float('0' <= s[0] <= '9')
    f[18] = float(al > 1 and up == al)
    f[19] = float(s[-1] == ':')
    f[20] = float(s[-1] == '.')
    f[21] = float(s[0] in '([')
    f[22] = float('_' in s)
    f[23] = float('\n' in s or '\r' in s)
    f[24] = float(bool(AGG.search(s)))
    f[25] = float(bool(TOT.match(s)))
    f[26] = float(bool(NOTE.match(s)))
    f[27] = float(bool(TITLE.match(s)))
    f[28] = float(low in NULL)
    f[29] = float(bool(FOOT.search(s)))
    f[30] = float(n > 60)
    f[31] = min(len(raw) - len(raw.lstrip()), 10) / 10
    w = [1 + fnv('0' * min(len(x), 6) if '0' <= x[0] <= '9' else x) % (NH - 1) for x in WORD.findall(low)[:NW]]
    return tuple(f), tuple(w + [0] * (NW - len(w))), v


def sums(V, out, col, by_rows=True, K=48):
    """Mark cells equal to a running sum of >=2 neighbours above/below (or left/right)."""
    A = V if by_rows else V.T
    n = A.shape[0]
    ok = ~np.isnan(A)
    Z = np.where(ok, A, 0.)
    for d, c in ((-1, col), (1, col + 1)):
        S = np.zeros_like(Z)
        C = np.zeros_like(Z)
        hit = np.zeros_like(ok)
        for k in range(1, min(K, n - 1) + 1):
            sh = np.zeros_like(Z)
            so = np.zeros_like(Z)
            if d < 0:
                sh[k:] = Z[:-k]
                so[k:] = ok[:-k]
            else:
                sh[:-k] = Z[k:]
                so[:-k] = ok[k:]
            S += sh
            C += so
            hit |= (so > 0) & (C >= 2) & (np.abs(S - Z) <= 2e-3 * np.abs(Z))
        hit &= ok & (np.abs(Z) > 1e-9)
        out[..., c] = hit if by_rows else hit.T


def featurize(grid, maxc=None):
    R = len(grid)
    C = max(1, max((len(r) for r in grid), default=1))
    if maxc:
        C = min(C, maxc)
    F = np.zeros((R, C, NF), np.float32)
    W = np.zeros((R, C, NW), np.int32)
    V = np.full((R, C), np.nan)
    for i, r in enumerate(grid):
        for j, s in enumerate(r[:C]):
            if s:
                a, b, v = cell(s)
                if a[0]:
                    F[i, j] = a
                    W[i, j] = b
                if v is not None:
                    V[i, j] = v
    sums(V, F, 32, True)
    sums(V, F, 34, False)
    return F.astype(np.float16), W.astype(np.int16)


RF = 8


def rowfeats(F):
    """Position features per row, relative to the used part of the sheet."""
    ne = F[..., 0] > 0
    R, C = ne.shape
    has = ne.any(1)
    idx = np.flatnonzero(has)
    a, b = (idx[0], idx[-1]) if len(idx) else (0, R - 1)
    o = np.zeros((R, RF), np.float32)
    r = np.arange(R)
    nc = max(1, ne.any(0).sum())
    o[:, 0] = has
    o[:, 1] = np.log1p(np.clip(r - a, 0, None)) / 5
    o[:, 2] = np.log1p(np.clip(b - r, 0, None)) / 5
    o[:, 3] = (r - a) / max(1, b - a)
    o[:, 4] = ne.sum(1) / nc
    o[:, 5] = np.where(has, ne.argmax(1), 0) / C
    o[:, 6] = ne.sum(1) == 1
    o[:, 7] = np.log1p(nc) / 4
    return o
