import duckdb,tempfile,csv,os
from common import load,CL
from evalreal import names_row
def probe(g,opt=''):
    f=tempfile.NamedTemporaryFile('w',suffix='.csv',delete=False,newline='',encoding='utf-8');csv.writer(f).writerows(g);f.close()
    try:
        s,h=duckdb.sql(f"select SkipRows,HasHeader from sniff_csv('{f.name}'{opt})").fetchall()[0]; return s if h else None
    except Exception as e: return 'error'
    finally: os.unlink(f.name)
def strip(r):
    r=list(r)
    while r and not r[-1].strip(): r.pop()
    return r
for s in ('troy','saus','cius','deex'):
    n=a=b=c=anyok=0;er=0
    for d in load(s):
        t=[CL.index(x) if x else -1 for x in d['line']];q=names_row(t)
        if q is None or len(d['grid'])>3000: continue
        g=d['grid'];h=[strip(r) for r in g];n+=1
        x=probe(g);y=probe(h);z=probe(h,', null_padding=true');er+=y=='error'
        a+=x==q;b+=y==q;c+=z==q;anyok+=q in(x,y,z)
    print(s,n,'padded %.3f stripped %.3f stripped+null_padding %.3f best-of-any %.3f errors %d'%(a/n,b/n,c/n,anyok/n,er),flush=True)
