"""Labels + grid -> clean JSON. Plain code, no model. Mirrored in engine.js."""
import re
from .feats import parse, NULL, MON

META, HEAD, GROUP, DATA, TOTAL, NOTE = range(6)
BOOL = {'true', 'false', 'yes', 'no', 'y', 'n'}
EMAIL = re.compile(r'^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$')
URL = re.compile(r'^https?://\S+$', re.I)
PHONE = re.compile(r'^(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?: ?x\d+)?$')
ZERO = re.compile(r'^0[0-9]+$')
DNUM = re.compile(r'^(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})(?:[ T](\d{1,2}:\d{2}(?::\d{2})?(?: ?[AP]M)?).*)?$', re.I)
DTXT1 = re.compile(r'^(' + MON + r')\.? (\d{1,2}),? (\d{4})$', re.I)
DTXT2 = re.compile(r'^(\d{1,2})[ -](' + MON + r')\.?[ -](\d{2}|\d{4})$', re.I)
M3 = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def clean(s):
    return re.sub(r'\s+', ' ', s).strip()


def date_parts(s):
    """-> (format, a, b, c) before day/month order is known"""
    m = DNUM.match(s)
    if m:
        a, sep, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
        if len(a) == 4 and len(c) <= 2:
            return ('YYYY%sMM%sDD' % (sep, sep), int(a), int(b), int(c))
        if len(a) <= 2 and len(c) in (2, 4):
            return ('?%s%s' % (sep, 'YYYY' if len(c) == 4 else 'YY'), int(a), int(b), int(c))
        return None
    m = DTXT1.match(s)
    if m:
        return ('Mon D, YYYY', int(m.group(3)), M3.index(m.group(1)[:3].lower()) + 1, int(m.group(2)))
    m = DTXT2.match(s)
    if m:
        y = int(m.group(3))
        return ('D Mon YYYY', y + (2000 if y < 50 else 1900) if y < 100 else y, M3.index(m.group(2)[:3].lower()) + 1, int(m.group(1)))
    return None


def iso(p, dayfirst):
    f, a, b, c = p
    if f[0] == '?':
        d, m, y = (a, b, c) if dayfirst else (b, a, c)
        if y < 100:
            y += 2000 if y < 50 else 1900
    else:
        y, m, d = a, b, c
    dim = [31, 29 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if not (1 <= m <= 12 and 1 <= d <= dim[m - 1]):
        return None
    return '%04d-%02d-%02d' % (y, m, d)


def kind(s):
    low = s.lower()
    if low in NULL or low == '':
        return 'null'
    if ZERO.match(s):
        return 'code'
    if parse(s) is not None:
        if '%' in s:
            return 'percent'
        if any(c in '$€£¥₹' for c in s):
            return 'currency'
        return 'number'
    if date_parts(s):
        return 'date'
    if low in BOOL:
        return 'boolean'
    if EMAIL.match(s):
        return 'email'
    if PHONE.match(s):
        return 'phone'
    if URL.match(s):
        return 'url'
    return 'text'


def column(vals):
    """vals: cleaned strings of the data rows. -> type info, converted values, issues [(i, why)]"""
    ks = [kind(v) for v in vals]
    n = {}
    for k in ks:
        if k != 'null':
            n[k] = n.get(k, 0) + 1
    tot = sum(n.values())
    if not tot:
        return {'type': 'empty'}, [None] * len(vals), []
    if n.get('code') and n['code'] + n.get('number', 0) >= .8 * tot:  # leading zeros: an identifier, keep as text
        return {'type': 'id'}, [None if k == 'null' else v for v, k in zip(vals, ks)], [(i, 'expected an id') for i, k in enumerate(ks) if k not in ('code', 'number', 'null')]
    numeric = n.get('number', 0) + n.get('currency', 0)
    best = max(n, key=lambda k: (n[k], k))
    if numeric >= .8 * tot and numeric >= n[best]:
        best = 'currency' if n.get('currency', 0) > .5 * numeric else 'number'
        ok = {'number', 'currency', 'code'}
    else:
        ok = {best}
    if best == 'text' or n[best] < .8 * tot and best not in ('number', 'currency'):
        return {'type': 'text'}, [None if v == '' or k == 'null' and v.lower() != 'x' else v for v, k in zip(vals, ks)], []
    info = {'type': best}
    out, bad = [], []
    if best == 'date':
        ps = [date_parts(v) if k == 'date' else None for v, k in zip(vals, ks)]
        amb = [p for p in ps if p and p[0][0] == '?']
        dayfirst = sum(p[1] > 12 for p in amb) > sum(p[2] > 12 for p in amb)
        fm = {}
        for p in ps:
            if p:
                f = p[0]
                if f[0] == '?':
                    f = ('DD%sMM%s' if dayfirst else 'MM%sDD%s') % (f[1], f[1]) + f[2:]
                fm[f] = fm.get(f, 0) + 1
        info['format'] = max(fm, key=lambda k: (fm[k], k))
        if amb and not any(p[1] > 12 or p[2] > 12 for p in amb):
            info['ambiguous_day_month'] = True
        for i, (v, k, p) in enumerate(zip(vals, ks, ps)):
            if k == 'null':
                out.append(None)
                continue
            d = iso(p, dayfirst) if p else None
            if d is None:
                bad.append((i, 'expected a date like ' + info['format']))
                out.append(v)
            else:
                out.append(d)
        return info, out, bad
    ints = True
    for i, (v, k) in enumerate(zip(vals, ks)):
        if k == 'null':
            out.append(None)
        elif k not in ok:
            bad.append((i, 'expected ' + ('an ' if best == 'email' else 'a ') + best))
            out.append(v)
        elif best in ('number', 'currency', 'percent'):
            x = parse(v)
            if x == int(x):
                x = int(x)
            else:
                ints = False
            out.append(x)
        elif best == 'boolean':
            out.append(v.lower() in ('true', 'yes', 'y'))
        else:
            out.append(v)
    if best == 'number' and ints:
        info['type'] = 'integer'
    return info, out, bad


def names(rows, cols):
    """Merge stacked header rows into one name per column."""
    parts = {c: [] for c in cols}
    for k, r in enumerate(rows):
        get = lambda c: clean(r[c]) if c < len(r) else ''
        below = lambda c: any(c < len(q) and clean(q[c]) for q in rows[k + 1:])
        cur, span = '', False
        for c in cols:
            t = get(c)
            if t:
                cur, span = t, k < len(rows) - 1 and below(c)
            elif span and below(c):
                t = cur
            else:
                span = False
            if t and (not parts[c] or parts[c][-1] != t):
                parts[c].append(t)
    out, seen = [], {}
    for i, c in enumerate(cols):
        n = ' '.join(parts[c]) or 'column_%d' % (i + 1)
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else '%s_%d' % (n, seen[n]))
    return out


def convert(grid, line):
    """line: label per row, -1 for blank rows"""
    meta, notes, tables = [], [], []
    cur = None

    def text(r):
        return clean(' '.join(c for c in map(clean, r) if c))

    def new(h):
        t = {'h': h, 'rows': [], 'tot': [], 'group': None}
        tables.append(t)
        return t
    pend = []
    prev = -1
    for i, (r, l) in enumerate(zip(grid, line)):
        if l == -1:
            continue
        if l == HEAD:
            pend.append(i)
            continue
        if pend:
            same = cur and [text(grid[k]) for k in pend] == [text(grid[k]) for k in cur['h']]
            if not same and not (cur and not cur['rows'] and not cur['tot']):
                cur = new(pend)
            elif not same:
                cur['h'] = cur['h'] + pend
            pend = []
        if l == META:
            meta.append(text(r))
        elif l == NOTE:
            notes.append(text(r))
        else:
            if cur is None:
                cur = new([])
            if l == GROUP:
                cur['group'] = text(r)
            elif l == DATA:
                cur['rows'].append((i, cur['group']))
            else:
                # a grand total, or a total right after a subtotal, belongs to the whole table
                whole = prev == TOTAL or re.search(r'\b(?:grand|overall)\b', text(r), re.I)
                cur['tot'].append((i, None if whole else cur['group']))
        prev = l
    if pend:
        new(pend)
    out = []
    for t in tables:
        rows = [grid[i] for i, _ in t['rows']]
        allr = rows + [grid[i] for i in t['h']] + [grid[i] for i, _ in t['tot']]
        w = max((len(r) for r in allr), default=0)
        cols = [c for c in range(w) if any(c < len(r) and r[c].strip() for r in allr)]
        nm = names([grid[i] for i in t['h']], cols)
        info, vals, issues = [], [], []
        for n, c in zip(nm, cols):
            a, v, bad = column([clean(r[c]) if c < len(r) else '' for r in rows])
            info.append(dict(name=n, **a))
            vals.append(v)
            issues += [{'row': t['rows'][i][0] + 1, 'column': n, 'value': v[i], 'problem': why} for i, why in bad]
        issues.sort(key=lambda x: x['row'])
        grouped = any(g for _, g in t['rows'])
        recs = []
        for k, (i, g) in enumerate(t['rows']):
            o = {'group': g} if grouped and 'group' not in nm else {}
            for n, v in zip(nm, vals):
                o[n] = v[k]
            recs.append(o)
        tot = []
        for i, g in t['tot']:
            o = {'group': g} if g else {}
            for n, c in zip(nm, cols):
                s = clean(grid[i][c]) if c < len(grid[i]) else ''
                if s:
                    x = parse(s)
                    o[n] = s if x is None else int(x) if x == int(x) else x
            tot.append(o)
        out.append({'header_rows': [i + 1 for i in t['h']], 'columns': info, 'rows': recs, 'totals': tot, 'issues': issues})
    return {'title': meta, 'tables': out, 'notes': notes}
