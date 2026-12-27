import gzip,json,random
CL=['metadata','header','group','data','derived','notes']
def load(n):
    out=[]
    for l in gzip.open(f'/home/claude/lanchiang/strudel/data/{n}.jl.gz','rt'):
        d=json.loads(l)
        t=[[('' if c is None else str(c)) for c in r] for r in d['table_array']]
        out.append(dict(name=n+'/'+d['file_name'],src=n,grid=t,line=[x if x in CL else None for x in d['line_annotation']],cell=[[x if x in CL else None for x in r] for r in d['annotations']],raw=d))
    ids=list(range(len(out)));random.Random(0).shuffle(ids)
    for k,i in enumerate(ids): out[i]['fold']=k%10
    return out
def prf(pairs):
    # pairs: list of (true,pred); returns per class f1, acc, macro
    import collections
    tp=collections.Counter();t=collections.Counter();p=collections.Counter()
    for a,b in pairs:
        t[a]+=1;p[b]+=1
        if a==b: tp[a]+=1
    f={c:(2*tp[c]/(t[c]+p[c]) if t[c]+p[c] else 0.) for c in CL}
    return f,sum(tp.values())/max(1,sum(t.values())),sum(f.values())/6
