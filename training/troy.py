"""Troy: 200 files from ten statistics sites, never used in training or tuning."""
import pickle,csv,io
from common import load,prf,CL
from tinysheet.net import label
from evalreal import names_row,duck,sniffer
D=load('troy');P=[];hd=0;m=d2=s=f=0;N=0
for d in D:
    y,p=label(d['grid'],fast=False)
    t=[CL.index(x) if x else -1 for x in d['line']]
    P+=[(CL[a],CL[b]) for a,b in zip(t,y) if a>=0 and b>=0]
    hd+=all((a==1)==(b==1) for a,b in zip(t,y) if a>=0)
    q=names_row(t)
    if q is None: continue
    N+=1;m+=names_row(y)==q;d2+=duck(d['grid'])==q;s+=sniffer(d['grid'])==q;f+=q==0
F,a,mm=prf(P);print({k:round(v,3) for k,v in F.items()},'acc %.3f macro %.3f'%(a,mm),'header rows exact %.3f'%(hd/len(D)))
print('column-name row found: model %.3f duckdb %.3f sniffer %.3f first-row %.3f of %d'%(m/N,d2/N,s/N,f/N,N))
