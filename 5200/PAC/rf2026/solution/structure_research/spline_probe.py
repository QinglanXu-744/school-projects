from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
d=pd.read_csv(ROOT/'analysis_data.csv')
idx=np.random.default_rng(42).permutation(len(d)); tr,va=idx[:32000],idx[32000:]
y=d.future_spend.to_numpy(); logy=np.log(y)
cat=d.select_dtypes('object').columns.tolist()
num=[c for c in d if c not in cat+['customer_id','future_spend']]
base=pd.DataFrame(index=d.index); spl=pd.DataFrame(index=d.index)
for c in num:
    v=d[c].fillna(d[c].iloc[tr].median()).to_numpy()
    med=np.median(v[tr]); q25,q75=np.quantile(v[tr],[.25,.75]); scale=max(q75-q25,1e-6)
    x=(v-med)/scale
    base[c]=x; spl[c]=x
    for j,k in enumerate(np.unique(np.quantile(x[tr],[.05,.15,.3,.5,.7,.85,.95]))):
        spl[c+'_hinge'+str(j)]=np.maximum(x-k,0)
    if (v>=0).all():
        spl['log1p_'+c]=np.log1p(v)
    if d[c].isna().any():
        spl[c+'_missing']=d[c].isna().astype(float)
dummies=pd.get_dummies(d[cat].fillna('Unknown'),drop_first=True,dtype=float)
members=pd.get_dummies(d.membership_program,drop_first=True,dtype=float)
results=[]
for kind in ['spline','spline_member','spline_member_pairs']:
    parts=[spl,dummies]
    if kind!='spline':
        for m in members:
            parts.append(spl.mul(members[m],axis=0).add_prefix(m+'X'))
    if kind.endswith('pairs'):
        pairs={}
        for i,c in enumerate(num):
            for f in num[:i]:
                pairs[c+'X'+f]=base[c]*base[f]
        parts.append(pd.DataFrame(pairs))
    z=pd.concat(parts,axis=1)
    means=z.iloc[tr].mean(); scales=z.iloc[tr].std().replace(0,1)
    X=np.column_stack([np.ones(len(d)),((z-means)/scales).to_numpy()])
    xtx=X[tr].T@X[tr]; xty=X[tr].T@logy[tr]
    for alpha in [.01,1,10,100]:
        pen=np.eye(X.shape[1])*alpha; pen[0,0]=0
        beta=np.linalg.solve(xtx+pen,xty)
        residual=logy[tr]-X[tr]@beta
        smear=np.mean(np.exp(residual))
        p=np.exp(X[va]@beta)*smear
        r={'kind':kind,'alpha':alpha,'features':X.shape[1],'rmse':float(np.mean((y[va]-p)**2)**.5),'clipped_rmse':float(np.mean((y[va]-np.clip(p,10,19999.99))**2)**.5),'log_resid_std':float(residual.std()),'smear':float(smear)}
        results.append(r); print(r,flush=True)
(Path(__file__).parent/'spline_results.json').write_text(json.dumps(results,indent=2))
