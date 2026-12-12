from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / 'analysis_data.csv')
rng = np.random.default_rng(42)
idx = rng.permutation(len(d))
tr, va = idx[:32000], idx[32000:]
y = d.future_spend.to_numpy()
cat = d.select_dtypes('object').columns.tolist()
num = [c for c in d if c not in cat + ['customer_id', 'future_spend']]

def design(kind):
    z = d[num].copy()
    for c in num:
        if z[c].isna().any():
            z[c+'_missing'] = z[c].isna().astype(float)
            z[c] = z[c].fillna(z[c].iloc[tr].median())
    if kind in ['log', 'log_interactions', 'log_squares']:
        for c in ['income','tenure_months','purchase_frequency','average_order_value','recency_days','avg_session_duration','pages_per_session']:
            z['ln_'+c] = np.log(z[c])
    for c in cat:
        cats = d[c].fillna('Unknown')
        z = pd.concat([z,pd.get_dummies(cats,prefix=c,drop_first=True,dtype=float)],axis=1)
    if kind == 'product':
        z['freq_aov'] = z.purchase_frequency*z.average_order_value
        z['freq_recency'] = z.purchase_frequency*z.recency_days
    if kind in ['log_squares','log_interactions']:
        for c in ['age','recency_days','tenure_months','satisfaction_score','promo_code_usage','return_rate','income','purchase_frequency','average_order_value']:
            z[c+'_sq'] = z[c]**2
    if kind == 'log_interactions':
        for m in [c for c in z if c.startswith('membership_program')]:
            for c in ['ln_purchase_frequency','ln_average_order_value','recency_days','ln_income','income_missing','return_rate_missing','promo_code_usage','satisfaction_score']:
                z[m+'X'+c] = z[m]*z[c]
    mean = z.iloc[tr].mean()
    scale = z.iloc[tr].std().replace(0,1)
    z = (z-mean)/scale
    return np.column_stack([np.ones(len(z)),z.to_numpy(dtype=float)]), ['intercept']+list(z.columns), mean, scale

def rmse(pred):
    return float(np.sqrt(np.mean((y[va]-pred)**2)))

results = []
for kind in ['raw','product','log','log_squares','log_interactions']:
    X, names, mean, scale = design(kind)
    for target in (['raw','log'] if kind in ['raw','product'] else ['log']):
        for unclip in ([False,True] if target=='log' else [False]):
            inds = tr[(y[tr]>10)&(y[tr]<19999.99)] if unclip else tr
            target_y = y[inds] if target=='raw' else np.log(y[inds])
            beta = np.linalg.lstsq(X[inds],target_y,rcond=1e-9)[0]
            fit = X[inds]@beta
            pred = X[va]@beta
            if target=='log':
                residual = target_y-fit
                smear = float(np.mean(np.exp(residual)))
                pred_exp = np.exp(pred)
                coef = {names[i]: float(beta[i]/scale.iloc[i-1]) for i in range(1,len(names))}
                results.append({'kind':kind,'target':target,'exclude_boundary':unclip,'rmse':rmse(np.clip(pred_exp,10,19999.99)),'rmse_smear':rmse(np.clip(pred_exp*smear,10,19999.99)),'smear':smear,'log_resid_std':float(residual.std()),'coefficients':coef})
            else:
                results.append({'kind':kind,'target':target,'rmse':rmse(np.maximum(pred,0))})
    print(kind, [(r['target'],r.get('exclude_boundary'),round(r['rmse'],2),round(r.get('rmse_smear',0),2)) for r in results if r['kind']==kind],flush=True)
(Path(__file__).parent/'probe_results.json').write_text(json.dumps(results,indent=2))
