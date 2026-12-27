import argparse, json, sys
from . import read

a = argparse.ArgumentParser(prog='tinysheet', description='Turn a messy spreadsheet into clean JSON.')
a.add_argument('file')
a.add_argument('-o', '--out', help='write JSON here instead of the screen')
a.add_argument('--explain', action='store_true', help='include the label given to every row')
o = a.parse_args()
s = json.dumps(read(o.file, o.explain), indent=2, ensure_ascii=False)
if o.out:
    open(o.out, 'w', encoding='utf-8').write(s)
else:
    sys.stdout.write(s + '\n')
