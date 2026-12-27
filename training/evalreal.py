"""Real files the model never saw: FiveThirtyEight tables and payroll files from unseen publishers.
Also compares where common tools think the column names are."""
import csv, io, os, pickle, sys, tempfile
import numpy as np, duckdb
from tinysheet.net import label, load


def names_row(y):
    """last row of the first header block (blank rows allowed inside); None if no header"""
    h = [i for i, a in enumerate(y) if a == 1]
    if not h:
        return None
    last = h[0]
    for i in range(h[0] + 1, len(y)):
        if y[i] == 1:
            last = i
        elif y[i] != -1:
            break
    return last


def duck(grid):
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(grid)
    try:
        s, h = duckdb.sql(f"select SkipRows, HasHeader from sniff_csv('{f.name}')").fetchall()[0]
        return s if h else None
    except Exception:
        return 'error'
    finally:
        os.unlink(f.name)


def sniffer(grid):
    b = io.StringIO()
    csv.writer(b).writerows(grid)
    try:
        return 0 if csv.Sniffer().has_header(b.getvalue()[:20000]) else None
    except csv.Error:
        return 'error'


if __name__ == '__main__':
    H = pickle.load(open('heldout.pkl', 'rb'))
    sets = {'fivethirtyeight': [(n, g[:200]) for n, g in H['ft']], 'payroll': [(n, g[:200]) for n, k, g, x in H['pay']]}
    # hand-checked exceptions to "row 1 is the header" live in truth.json
    import json
    truth = json.load(open('truth.json')) if os.path.exists('truth.json') else {}
    for s, fs in sets.items():
        ok = extra = 0
        dis = []
        dk = sn = first = 0
        for n, g in fs:
            t = truth.get(n, 0)
            if t == 'skip':
                fs = [x for x in fs if x[0] != n]
                continue
            y, p = label(g)
            m = names_row(y)
            good = m == t
            ok += good
            clean = good and all(a in (3, -1) for a in y[(t if t is not None else -1) + 1:])
            extra += clean
            dk += duck(g) == t
            sn += sniffer(g) == t
            first += t == 0
            if not good:
                dis.append((n, m, g[:3], [y[i] for i in range(min(8, len(y)))]))
        N = len(fs)
        print(f'{s}: {N} files | header row: model {ok/N:.1%}  DuckDB {dk/N:.1%}  csv.Sniffer {sn/N:.1%}  assume-first-row {first/N:.1%} | every row right {extra/N:.1%}')
        if '-v' in sys.argv:
            for n, m, g, y in dis[:45]:
                print('  ', n[-50:], 'pred', m, y, '|', ' // '.join(' ; '.join(c[:14] for c in r[:6]) for r in g))
