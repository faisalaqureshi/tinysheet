"""Pool the 10 folds (all trained with the same recipe as the shipped model)."""
import pickle,os
from common import prf,CL
pub={'saus':[.984,.960,.882,.987,.599,.984,.899],'cius':[.994,.972,.984,.996,.834,.978,.960],'deex':[.797,.807,.357,.989,.548,.761,.710]}
pubc={'saus':.890,'cius':.884,'deex':.700}
ks=[k for k in range(10) if os.path.exists(f'm_f{k}_res.pkl')];print('folds',ks)
R=[pickle.load(open(f'm_f{k}_res.pkl','rb')) for k in ks]
nm=lambda z:[(CL[a],CL[b]) for a,b in z]
for s in pub:
    L=[x for r in R for x in r[s][0]];C=[x for r in R for x in r[s][1]];H=[x for r in R for x in r[s][2]]
    f,a,m=prf(nm(L));fc,ac,mc=prf(nm(C))
    print(s,'files',len(H),'rows',len(L));print('  ours   ',' '.join(f'{f[c]:.3f}' for c in CL),f'macro {m:.3f} acc {a:.3f} | cells macro {mc:.3f} | header exact {sum(H)/len(H):.3f}')
    print('  strudel',' '.join(f'{x:.3f}' for x in pub[s][:6]),f'macro {pub[s][6]:.3f}          | cells macro {pubc[s]:.3f}')
