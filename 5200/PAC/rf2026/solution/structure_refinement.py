"""One alternate split and one residual-model screen; not independent final tests."""
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits
from common import CATS, MODELS, ROOT, features, get_folds, load_data, rmse
from structure_models import MembershipSplineModel


def screen_direct():
    train,test=load_data(); y=train.future_spend.to_numpy(); folds=get_folds(y)
    ti,vi=np.where(folds!=0)[0],np.where(folds==0)[0]
    base=joblib.load(MODELS/'parametric_spline_fold0.joblib')
    x=features(train,engineered=True)
    x_tr=x.iloc[ti].copy(); x_va=x.iloc[vi].copy()
    p_tr=base.predict(train.iloc[ti],mode='exp'); p_va=base.predict(train.iloc[vi],mode='exp')
    x_tr['parametric_prediction']=p_tr; x_va['parametric_prediction']=p_va
    x_tr['parametric_log_prediction']=np.log(p_tr); x_va['parametric_log_prediction']=np.log(p_va)
    model=CatBoostRegressor(iterations=2400,depth=6,learning_rate=.035,l2_leaf_reg=8,
                            loss_function='RMSE',random_seed=5200,thread_count=3,
                            allow_writing_files=False,verbose=False)
    model.fit(x_tr,y[ti],cat_features=CATS,eval_set=(x_va,y[vi]),early_stopping_rounds=150)
    pred=model.predict(x_va)
    result={'fold':0,'score':rmse(y[vi],pred),'best_iteration':int(model.best_iteration_),
            'note':'Single-fold screen; parametric training features generated in-sample by a low-complexity fitted model. Validation uses its disjoint fitted base.'}
    path=ROOT/'structure_research'/'direct_feature_screen.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(ROOT/'structure_research'/'direct_feature_screen.npz',valid=vi,prediction=pred)
    model.save_model(str(MODELS/'parametric_direct_screen_fold0.cbm'))
    print(json.dumps(result),flush=True)


def main():
    train,test=load_data(); y=train.future_spend.to_numpy()
    bins=pd.qcut(pd.Series(y).rank(method='first'),10,labels=False)
    ti,vi=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=2026).split(train,bins))
    with threadpool_limits(limits=3):
        model=MembershipSplineModel().fit(train.iloc[ti],y[ti])
        checks={'alternate_split':{'seed':2026,'train_rows':len(ti),'validation_rows':len(vi),
                'description':'Sensitivity recheck after prior structural exploration; not an untouched holdout.',
                'scores':{mode:rmse(y[vi],model.predict(train.iloc[vi],mode)) for mode in ['smear','scale','exp','exp_clip']}}}
        print(json.dumps(checks),flush=True)
        folds=get_folds(y); ti,vi=np.where(folds!=0)[0],np.where(folds==0)[0]
        base=joblib.load(MODELS/'parametric_spline_fold0.joblib')
        p_tr=base.predict(train.iloc[ti],mode='exp'); p_va=base.predict(train.iloc[vi],mode='exp')
        x=features(train,engineered=True)
        x_tr=x.iloc[ti].copy(); x_va=x.iloc[vi].copy()
        x_tr['parametric_prediction']=p_tr; x_va['parametric_prediction']=p_va
        x_tr['parametric_log_prediction']=np.log(p_tr); x_va['parametric_log_prediction']=np.log(p_va)
        residual=y[ti]-p_tr
        correction=CatBoostRegressor(iterations=1400,depth=4,learning_rate=.03,l2_leaf_reg=20,
                                    loss_function='RMSE',random_seed=5200,thread_count=3,
                                    allow_writing_files=False,verbose=False)
        correction.fit(x_tr,residual,cat_features=CATS,eval_set=(x_va,y[vi]-p_va),early_stopping_rounds=150)
        added=correction.predict(x_va)
        checks['residual_screen']={'fold':0,'baseline_rmse':rmse(y[vi],p_va),
             'corrected_rmse':rmse(y[vi],np.maximum(p_va+added,0)),
             'half_correction_rmse':rmse(y[vi],np.maximum(p_va+.5*added,0)),
             'best_iteration':int(correction.best_iteration_),
             'description':'One fold only; early stopping uses this validation fold. Requires all-fold verification before selection.'}
        print(json.dumps(checks['residual_screen']),flush=True)
        importance=sorted(zip(x_tr.columns,correction.feature_importances_),key=lambda pair:pair[1],reverse=True)[:12]
        checks['residual_screen']['top_importance']=[(a,float(b)) for a,b in importance]
        (ROOT/'structure_research'/'refinement_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
        correction.save_model(str(MODELS/'parametric_residual_screen_fold0.cbm'))


if __name__=='__main__':
    main()
