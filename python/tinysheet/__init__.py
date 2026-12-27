"""tinysheet: messy spreadsheet -> clean JSON, with a model that fits in a few hundred KB.

    import tinysheet
    result = tinysheet.read('report.csv')      # or .xlsx (needs openpyxl), .tsv, .txt
    result = tinysheet.parse_grid(rows)        # rows = list of lists of strings
"""
import csv, io
from .net import label
from .convert import convert

LABELS = ['title', 'header', 'group', 'data', 'total', 'note']


def sniff(text):
    lines = [l for l in text.splitlines()[:60] if l.strip()]
    best, delim = 0, ','
    for d in ',\t|;':
        c = sorted(l.count(d) for l in lines)
        if not c:
            continue
        m = c[int(len(c) * .6)]
        if m:
            s = sum(x >= m for x in c) / len(c) * min(m, 30) ** .5
            if s > best:
                best, delim = s, d
    return delim


def grid_from_text(text):
    csv.field_size_limit(10 ** 7)
    return [list(r) for r in csv.reader(io.StringIO(text.replace('\0', ''), newline=''), delimiter=sniff(text))]


def _decode(b):
    for e in ('utf-8-sig', 'cp1252', 'latin-1'):
        try:
            return b.decode(e)
        except UnicodeDecodeError:
            pass


def _cell(v):
    if v is None:
        return ''
    if hasattr(v, 'strftime'):
        return v.strftime('%Y-%m-%d') if hasattr(v, 'year') else str(v)
    return str(v)


def grids(path):
    if str(path).lower().endswith(('.xlsx', '.xlsm')):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        return {ws.title: [[_cell(v) for v in r] for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}
    with open(path, 'rb') as f:
        return {None: grid_from_text(_decode(f.read()))}


def find_header(grid, y, p):
    """No header anywhere, and an unsure first row made only of words: call it the header."""
    if 1 in y:
        return y
    i = next((i for i, a in enumerate(y) if a != -1), None)
    if i is None or y[i] != 3 or p[i] >= .8 or 3 not in y[i + 1:]:
        return y
    c = [s.strip() for s in grid[i] if s.strip()]
    if len(c) < 2 or len(set(c)) < len(c) or any(ch in '0123456789' for s in c for ch in s):
        return y
    return y[:i] + [1] + y[i + 1:]


def keep_data(grid, y, p):
    """Never drop a record on a guess."""
    # an unsure title, group or note row with 2+ filled cells stays data
    y = [3 if a in (0, 2, 5) and q < .65 and sum(bool(c.strip()) for c in r) > 1 else a for r, a, q in zip(grid, y, p)]
    # a group with nothing under it is not a group
    after = 5
    for i in range(len(y) - 1, -1, -1):
        if y[i] == -1:
            continue
        if y[i] == 2 and after == 5:
            y[i] = 3
        after = y[i]
    return y


def parse_grid(grid, explain=False):
    if not grid:
        return {'title': [], 'tables': [], 'notes': []}
    y, p = label(grid)
    y = find_header(grid, keep_data(grid, y, p), p)
    out = convert(grid, y)
    out['unsure_rows'] = [i + 1 for i, (a, b) in enumerate(zip(y, p)) if a >= 0 and b < .6]
    if explain:
        out['row_labels'] = [None if a < 0 else LABELS[a] for a in y]
    return out


def read(path, explain=False):
    g = grids(path)
    if list(g) == [None]:
        return parse_grid(g[None], explain)
    return {'sheets': {k: parse_grid(v, explain) for k, v in g.items()}}
