"""Turn clean public tables into labeled messy sheets, and set aside unseen test tables."""
import csv, glob, os, pickle, random, re, hashlib
csv.field_size_limit(10**7)
RD = '/home/claude/vincentarelbundock/rdatasets'
FT = '/home/claude/fivethirtyeight/data'
rnd = random.Random(1)


def rows(p, n=400):
    out = []
    with open(p, encoding='utf-8-sig', errors='replace', newline='') as f:
        for i, r in enumerate(csv.reader(f)):
            if i > n:
                break
            out.append(r)
    return out


def isnum(s):
    return bool(re.match(r'^-?\d*\.?\d+(e[-+]?\d+)?$', s.strip(), re.I))


def nice(h):
    h = re.sub(r'([a-z])([A-Z])', r'\1 \2', h)
    h = re.sub(r'[._]+', ' ', h).strip()
    return h[:1].upper() + h[1:]


NOTES = ['Source: {t}', 'Note: figures may not add due to rounding.', '* preliminary', '1 Excludes missing values.', 'Source: U.S. Census Bureau.',
         'NA = not available', 'Prepared by {w} department', 'Note: {t}', '(1) Includes estimates.', 'Data are subject to revision.', '** p < 0.05',
         'Last updated {d}', 'Confidential - internal use only', 'See appendix for definitions.', 'Generated on {d}', 'For questions contact {w}@example.com']
META = ['{t}', '{t}', '{t}', 'Table {n}. {t}', 'Report: {t}', '{w} Report', 'As of {d}', 'Run date: {d}', '{y}', 'FY {y}', 'Company: {w}', 'Prepared for: {w}',
        '(in thousands)', 'Export from {w}', 'Page 1 of {n}', 'Period: {d} to {d}', 'Filters: {w} = All', 'Quarterly summary', 'Draft']
MON = 'January February March April May June July August September October November December'.split()


def date(r):
    y, m, d = r.randint(1995, 2026), r.randint(1, 12), r.randint(1, 28)
    return r.choice([f'{m}/{d}/{y}', f'{y}-{m:02d}-{d:02d}', f'{MON[m-1]} {d}, {y}', f'{d:02d}-{MON[m-1][:3]}-{y}', f'{m:02d}/{d:02d}/{y%100:02d}'])


def fill(t, r, title, words):
    return t.format(t=title, n=r.randint(1, 40), w=r.choice(words), d=date(r), y=r.randint(1995, 2026)) if '{' in t else t


def fmtnum(s, k):
    try:
        v = float(s)
    except ValueError:
        return s
    if k == 0:
        return s
    if k == 1:
        return f'{v:,.0f}' if v == int(v) else f'{v:,.2f}'
    if k == 2:
        return f'${v:,.2f}'
    if k == 3:
        return f'{v:.1f}'
    if k == 4:
        return f'({abs(v):,.0f})' if v < 0 else f'{v:,.0f}'
    return s


def make(tab, title, words, r):
    head, body = tab
    ncol = min(len(head), r.choice([3, 4, 5, 6, 7, 8, 10, 12, 16, 22]))
    if ncol < 2:
        return None
    cs = sorted(r.sample(range(len(head)), ncol)) if r.random() < .7 else list(range(ncol))
    st = r.randrange(0, max(1, len(body) - 4))
    B = [[(x[c] if c < len(x) else '') for c in cs] for x in body[st:st + r.choice([3, 6, 10, 20, 35, 60, 80])]]
    if len(B) < 2:
        return None
    H = [head[c] for c in cs]
    if r.random() < .55:
        H = [nice(h) for h in H]
    u = r.random()
    if u < .12:
        H = [h.upper() for h in H]
    elif u < .17:
        H = [h.lower() for h in H]
    num = [sum(isnum(b[j]) for b in B) > .7 * len(B) for j in range(ncol)]
    if r.random() < .15:  # wide period headers over numbers
        y = r.randint(1980, 2018)
        k = r.choice([lambda i: str(y + i), lambda i: MON[i % 12], lambda i: f'Q{i%4+1} {y+i//4}', lambda i: MON[i % 12][:3] + f'-{y%100:02d}'])
        i = 0
        for j in range(ncol):
            if num[j]:
                H[j] = k(i)
                i += 1
    nh = r.random() < .08  # no header at all
    grid, line, cell = [], [], []

    def add(row, l, c):
        grid.append(row)
        line.append(l)
        cell.append([(c if isinstance(c, str) else c[j]) if row[j].strip() else None for j in range(len(row))])

    def blank():
        grid.append([''] * ncol)
        line.append(None)
        cell.append([None] * ncol)
    messy = r.random() < .75
    if messy and r.random() < .7:
        for _ in range(r.choice([1, 1, 2, 2, 3, 4, 5])):
            m = fill(r.choice(META), r, title, words)
            row = [''] * ncol
            row[0 if r.random() < .85 else r.randrange(ncol)] = m
            if ncol > 3 and r.random() < .12:
                row[1] = fill(r.choice(['{d}', '{w}', '{y}', '{n}']), r, title, words)
            add(row, 'metadata', 'metadata')
            if r.random() < .15:
                blank()
        for _ in range(r.choice([0, 0, 1, 1, 2])):
            blank()
    fk = [r.choice([0, 0, 1, 1, 2, 3, 4]) if r.random() < .5 else 0 for _ in range(ncol)]
    gcol = None
    if messy and r.random() < .22:  # group rows
        c = [j for j in range(ncol) if not num[j] and 2 <= len({b[j] for b in B}) <= max(2, len(B) // 2)]
        if c and ncol > 2:
            gcol = r.choice(c)
    if not nh:
        if messy and r.random() < .2 and ncol >= 4:  # spanning header above
            row = [''] * ncol
            for j in range(r.randrange(0, 2), ncol, r.choice([2, 3, 4])):
                row[j] = r.choice(words).title() if r.random() < .6 else str(r.randint(1990, 2026))
            if sum(bool(x) for x in row) >= 1:
                add(row, 'header', 'header')
        hh = list(H)
        if gcol is not None:
            hh[gcol] = ''
        if messy and r.random() < .15:  # header wrapped onto two rows
            a = [' '.join(h.split()[:-1]) for h in hh]
            b = [h.split()[-1] if h.split() else '' for h in hh]
            if any(a):
                add(a, 'header', 'header')
            add(b, 'header', 'header')
        else:
            add(hh, 'header', 'header')
        if messy and r.random() < .08:
            add([r.choice(['($)', '(%)', '(000s)', 'USD', 'count', 'kg', 'text', 'number']) if r.random() < .8 else '' for _ in range(ncol)], 'header', 'header')
        if messy and r.random() < .08:
            blank()
    lab = next((j for j in range(ncol) if not num[j] and j != gcol), 0)
    der = messy and r.random() < .35 and any(num)
    top = der and r.random() < .25
    word = r.choice(['Total', 'TOTAL', 'Grand Total', 'Sum', 'Average', 'Totals', 'All ' + r.choice(words)])

    def total(rs, w):
        row = [''] * ncol
        for j in range(ncol):
            if num[j]:
                v = [float(b[j]) for b in rs if isnum(b[j])]
                if v:
                    s = sum(v)
                    if 'verage' in w:
                        s /= len(v)
                    row[j] = fmtnum(repr(round(s, 4)), fk[j])
        lj = lab if not num[lab] else 0
        row[lj] = w
        add(row, 'derived', ['group' if j == lj else 'derived' for j in range(ncol)])

    def data(b):
        row = [fmtnum(x, fk[j]) if num[j] else x for j, x in enumerate(b)]
        if gcol is not None:
            row[gcol] = ''
        if any(x.strip() for x in row):
            add(row, 'data', 'data')
    if top:
        total(B, word)
    if gcol is not None:
        gs = {}
        for b in B:
            gs.setdefault(b[gcol] or 'Other', []).append(b)
        for g, rs in gs.items():
            row = [''] * ncol
            row[0] = nice(g) + r.choice(['', '', ':'])
            add(row, 'group', 'group')
            for b in rs:
                data(b)
            if der and r.random() < .7:
                total(rs, r.choice(['Subtotal', 'Total ' + nice(g), 'Sub-total']))
            if r.random() < .15:
                blank()
    else:
        for b in B:
            data(b)
            if messy and r.random() < .01:
                blank()
    if der and not top:
        if r.random() < .2:
            blank()
        total(B, word)
    if messy and r.random() < .45:
        for _ in range(r.choice([0, 1, 1])):
            blank()
        for _ in range(r.choice([1, 1, 2, 3])):
            row = [''] * ncol
            row[0] = fill(r.choice(NOTES), r, title, words)
            add(row, 'notes', 'notes')
    if messy and r.random() < .1:  # shifted right by an empty column
        grid = [[''] + g for g in grid]
        cell = [[None] + c for c in cell]
    return dict(grid=grid, line=line, cell=cell)


if __name__ == '__main__':
    tabs = []
    for m in csv.DictReader(open(RD + '/datasets.csv', encoding='utf-8')):
        p = f"{RD}/csv/{m['Package']}/{m['Item']}.csv"
        if not os.path.exists(p) or int(m['Cols'] or 0) < 2 or int(m['Rows'] or 0) < 5:
            continue
        t = rows(p)
        if t and t[0][0] in ('rownames', ''):
            t = [x[1:] for x in t]
        if len(t) > 5 and len(t[0]) >= 2:
            tabs.append((t[0], t[1:], m['Title'] or m['Item']))
    words = sorted({w for _, _, t in tabs for w in re.findall(r'[A-Za-z]{4,}', t)})
    real = pickle.load(open('real.pkl', 'rb'))
    # payroll sources are split by origin (state or archive): never the same publisher in train and test
    pay_tr, pay_te = [], []
    for n, d, rs, ex in real:
        if '#Overview' in n or '#Metadata' in n:
            continue
        parts = n.split('/')
        key = parts[0] if parts[0] != 'arch' else parts[1].split('_')[1]
        (pay_te if int(hashlib.md5(key.encode()).hexdigest(), 16) % 5 < 2 else pay_tr).append((n, key, rs, ex))
    print('general tables', len(tabs), 'payroll train/test', len(pay_tr), len(pay_te), 'test origins', sorted({k for _, k, _, _ in pay_te}))
    seen = set()
    for n, k, rs, ex in pay_tr:
        h = tuple(rs[0])
        if sum(bool(c.strip()) and not isnum(c) for c in h) < .8 * max(1, sum(bool(c.strip()) for c in h)) or (k, h) in seen or len(rs) < 20:
            continue
        seen.add((k, h))
        for _ in range(4):
            tabs.append((list(h), rs[1:] + ex, 'Employee compensation ' + k.upper()))
    out = []
    while len(out) < 9000:
        h, b, t = rnd.choice(tabs)
        try:
            s = make((h, b), t, words, rnd)
        except (ValueError, OverflowError):
            continue
        if s and len(s['grid']) <= 160:
            s.update(name=f'syn{len(out)}', src='syn')
            out.append(s)
    pickle.dump(out, open('syn.pkl', 'wb'))
    te = []
    for p in sorted(glob.glob(FT + '/**/*.csv', recursive=True)):
        t = rows(p, 200)
        if len(t) > 5:
            te.append((os.path.relpath(p, FT), t))
    pickle.dump(dict(ft=te, pay=pay_te), open('heldout.pkl', 'wb'))
    print('synthetic', len(out), 'fivethirtyeight test files', len(te))
    for s in out[3:6]:
        print('---')
        for g, l in list(zip(s['grid'], s['line']))[:9]:
            print(l, '|', ' ; '.join(x[:18] for x in g[:7]))
