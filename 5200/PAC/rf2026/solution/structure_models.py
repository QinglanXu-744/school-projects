"""Regularized membership-specific spline models, with fold-local preprocessing.

Run from this directory:
  OPENBLAS_NUM_THREADS=3 .venv/bin/python -c 'from structure_models import main; main()'
Saved models support predict(frame, mode='smear'|'scale'|'exp'|'exp_clip').
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import CATS, MODELS, get_folds, load_data, rmse, save_result


class MembershipSplineModel:
    def __init__(self, alpha=100.0, exp_alpha=50.0, max_iter=12):
        self.alpha = alpha
        self.exp_alpha = exp_alpha
        self.max_iter = max_iter

    def _numeric(self, frame, fit=False):
        if fit:
            self.num = [c for c in frame if c not in CATS + ['customer_id', 'future_spend']]
            self.statistics = {}
        values = {}
        for c in self.num:
            raw = frame[c].to_numpy(dtype=float)
            missing = np.isnan(raw)
            if fit:
                observed = raw[~missing]
                median = float(np.median(observed))
                filled = np.where(missing, median, raw)
                q25, q75 = np.quantile(filled, [.25,.75])
                scale = max(float(q75-q25), 1e-6)
                z = (filled-median)/scale
                knots = np.unique(np.quantile(z,[.05,.15,.30,.50,.70,.85,.95]))
                self.statistics[c] = {'median':median, 'scale':scale, 'knots':knots,
                                      'missing':bool(missing.any()), 'log':bool((filled>=0).all())}
            state = self.statistics[c]
            v = np.where(missing,state['median'],raw)
            z = (v-state['median'])/state['scale']
            values[c] = z
            for j,k in enumerate(state['knots']):
                values[c+'_hinge'+str(j)] = np.maximum(z-k,0)
            if state['log']:
                values['log1p_'+c] = np.log1p(np.maximum(v,0))
            if state['missing']:
                values[c+'_missing'] = missing.astype(float)
        return pd.DataFrame(values,index=frame.index)

    def _design(self, frame, fit=False):
        z = self._numeric(frame,fit)
        parts = [z]
        if fit:
            self.levels = {c:sorted(frame[c].fillna('Unknown').astype(str).unique()) for c in CATS}
        for c in CATS:
            v = frame[c].fillna('Unknown').astype(str)
            parts.append(pd.DataFrame({c+'_'+level:(v==level).astype(float) for level in self.levels[c][1:]},index=frame.index))
        member = frame.membership_program.fillna('Unknown').astype(str)
        for level in self.levels['membership_program'][1:]:
            parts.append(z.mul((member==level).astype(float),axis=0).add_prefix(level+'X'))
        design = pd.concat(parts,axis=1)
        if fit:
            self.columns = design.columns.tolist()
            self.means = design.mean().to_numpy()
            self.scales = design.std().replace(0,1).to_numpy()
        x = (design[self.columns].to_numpy()-self.means)/self.scales
        return np.column_stack([np.ones(len(x)),x])

    def fit(self, frame, y):
        X = self._design(frame,True)
        y = np.asarray(y)
        log_y = np.log(y)
        penalty = np.eye(X.shape[1]); penalty[0,0] = 0
        self.log_beta = np.linalg.solve(X.T@X+self.alpha*penalty,X.T@log_y)
        eta = X@self.log_beta
        p = np.exp(eta)
        self.smear = float(np.mean(np.exp(log_y-eta)))
        self.scale = float(np.sum(p*y)/np.sum(p*p))
        self.minimum = float(y.min()); self.maximum = float(y.max())
        beta = self.log_beta.copy(); beta[0] += np.log(self.scale)
        self.history = []
        def objective(b):
            pred = np.exp(np.clip(X@b,-10,16))/1000
            return float(np.square(y/1000-pred).sum()+self.exp_alpha*np.square(b[1:]).sum())
        previous = objective(beta)
        for iteration in range(self.max_iter):
            mean = np.exp(np.clip(X@beta,-10,16))/1000
            residual = y/1000-mean
            hess = X.T@(X*np.square(mean)[:,None])+self.exp_alpha*penalty
            gradient = X.T@(mean*residual)-self.exp_alpha*(penalty@beta)
            step = np.linalg.solve(hess,gradient)
            accepted = False
            for fraction in [1.0,.5,.25,.1,.05,.01]:
                candidate = beta+fraction*step
                value = objective(candidate)
                if np.isfinite(value) and value < previous:
                    relative = (previous-value)/max(previous,1e-10)
                    beta,previous = candidate,value
                    accepted = True
                    break
            self.history.append({'iteration':iteration,'objective':previous,'accepted':accepted})
            if not accepted or relative < 1e-6:
                break
        self.exp_beta = beta
        return self

    def predict(self, frame, mode='smear'):
        X = self._design(frame)
        if mode in ['smear','scale']:
            prediction = np.exp(np.clip(X@self.log_beta,-10,16))
            prediction *= self.smear if mode=='smear' else self.scale
        elif mode in ['exp','exp_clip']:
            prediction = np.exp(np.clip(X@self.exp_beta,-10,16))
            if mode=='exp_clip':
                prediction = np.clip(prediction,self.minimum,self.maximum)
        else:
            raise ValueError(mode)
        return prediction


def main():
    train,test = load_data(); y=train.future_spend.to_numpy(); folds=get_folds(y)
    modes=['smear','scale','exp','exp_clip']
    oof={m:np.zeros(len(y)) for m in modes}; test_preds={m:np.zeros(len(test)) for m in modes}
    metadata=[]
    MODELS.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=3):
        for fold in range(5):
            ti,vi=np.where(folds!=fold)[0],np.where(folds==fold)[0]
            model=MembershipSplineModel().fit(train.iloc[ti],y[ti])
            details={'fold':fold,'features':len(model.columns)+1,'smear':model.smear,'scale':model.scale,'history':model.history}
            for mode in modes:
                oof[mode][vi]=model.predict(train.iloc[vi],mode)
                test_preds[mode]+=model.predict(test,mode)/5
                details[mode+'_rmse']=rmse(y[vi],oof[mode][vi])
            metadata.append(details)
            joblib.dump(model,MODELS/f'parametric_spline_fold{fold}.joblib')
            print(json.dumps(details),flush=True)
        for mode in modes:
            save_result('parametric_spline_'+mode,y,oof[mode],test_preds[mode],folds,
                        {'class':'MembershipSplineModel','log_alpha':100,'exp_alpha':50,'fold_details':metadata,
                         'preprocessing':'All medians, spline knots, levels, scaling and calibration fit within each training fold.',
                         'test_prediction':'Mean of five fold-specific models.',
                         'clipping':'Only exp_clip uses each training fold observed target bounds; no test target assumption.'})


if __name__=='__main__':
    main()
