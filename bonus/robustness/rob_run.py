import sys,time,json,pickle; sys.path.insert(0,'/home/claude/w/xai')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
O='/home/claude/w/xai/out_rob/'; T0=time.time(); SEEDS=[0,1,2]
LV={'missing':[0,.05,.10,.20,.30,.50],'noise':[0,.1,.25,.5,1.0],'extreme':[0,.01,.05,.10,.20]}
# ---------------- generic corruption functions ----------------
def corrupt(X,kind,lvl,rng,num_cols,cont_cols,ref,cls=False):
    X=X.copy()
    if lvl==0: return X
    if kind=='missing':
        for c in num_cols: X.loc[rng.random(len(X))<lvl,c]=np.nan
    elif kind=='noise':
        e_dd=rng.normal(0,lvl*ref['std']['delivery_days'],len(X)) if cls else None
        for c in cont_cols:
            if cls and c in('delivery_days','delay_days'):
                X[c]=X[c]+e_dd; continue            # same error on both so that delay = delivery - estimate still holds
            v=X[c]+rng.normal(0,lvl*ref['std'][c],len(X))
            if ref['min'][c]>=0: v=v.clip(lower=0)
            X[c]=v
        if cls: X['is_late']=(X['delay_days']>0).astype(int)
    elif kind=='extreme':
        for c in cont_cols:
            m=rng.random(len(X))<lvl; new=2*ref['max'][c]
            if cls and c=='delay_days': continue
            if cls and c=='delivery_days': X.loc[m,'delay_days']=X.loc[m,'delay_days']+(new-X.loc[m,'delivery_days'])
            X.loc[m,c]=new
        if cls: X['is_late']=(X['delay_days']>0).astype(int)
    return X
def single(X,c,mode,ref,rng,cls=False):
    X=X.copy()
    if mode=='missing': X[c]=np.nan
    else:
        v=X[c]+rng.normal(0,0.5*ref['std'][c],len(X))
        if ref['min'][c]>=0: v=v.clip(lower=0)
        X[c]=v
        if cls and c=='delivery_days': pass
    return X
rows=[]; sens=[]
def run_task(task,models,Xtr,Xte,yte,num_cols,cont_cols,metric_fn,cls=False):
    ref={'std':Xtr[cont_cols].std().to_dict(),'min':Xtr[cont_cols].min().to_dict(),'max':Xtr[cont_cols].max().to_dict()}
    for kind,lvls in LV.items():
        for lvl in lvls:
            for s in (SEEDS if lvl>0 else [0]):
                Xc=corrupt(Xte,kind,lvl,np.random.default_rng(1000+s),num_cols,cont_cols,ref,cls)
                for mn,m in models.items(): rows.append(dict(task=task,model=mn,scenario=kind,level=lvl,seed=s,**metric_fn(mn,m,Xc,yte)))
        print(task,kind,'done',round(time.time()-T0,1),flush=True)
    base={mn:metric_fn(mn,m,Xte,yte) for mn,m in models.items()}
    mn0=list(models)[0]; m0=models[mn0]
    for c in cont_cols+[x for x in num_cols if x not in cont_cols]:
        for mode in ('noise_0.5std','missing_100%'):
            if mode.startswith('noise') and c not in cont_cols: continue
            Xc=single(Xte,c,'noise' if mode.startswith('noise') else 'missing',ref,np.random.default_rng(5),cls)
            if cls and c=='delivery_days': Xc['is_late']=Xte['is_late']
            sens.append(dict(task=task,feature=c,mode=mode,**{k:v for k,v in metric_fn(mn0,m0,Xc,yte).items()},**{'base_'+k:v for k,v in base[mn0].items()}))
# ---------------- regression ----------------
exec(open('/home/claude/w/xai/setup_reg.py').read())
from sklearn.metrics import mean_squared_error as _m
ridge=g['make_pipe'](Ridge(alpha=10),feat='plus',cap='none',scaler='standard',impute=('median',False),pca=None,select=None).fit(Xd,yd)
reg_models={'HistGB (selected)':model,'Ridge (comparison)':ridge}
rcont=['approval_time_minutes','estimated_delivery_days','total_price','total_freight','avg_item_price','avg_freight_per_item','products_per_seller','freight_to_price_ratio']
rnum=list(Xd.select_dtypes('number').columns)
def rmet(mn,m,X,y): p=m.predict(X); return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)))
run_task('regression',reg_models,Xd,Xt,yt,rnum,rcont,rmet)
# ---------------- classification ----------------
exec(open('/home/claude/w/xai/setup_cls.py').read())
rf=g['build_pipeline'](RandomForestClassifier(class_weight='balanced_subsample',random_state=SEED,n_jobs=1,**RFP),**PREP).fit(Xd,yd)
lr=g['build_pipeline'](LogisticRegression(C=0.01,class_weight='balanced',max_iter=3000,random_state=SEED),**PREP).fit(Xd,yd)
cls_models={'RandomForest (selected)':rf,'LogisticRegression (comparison)':lr}
ccont=['total_price','total_freight','avg_item_price','avg_freight_per_item','freight_to_price_ratio','payment_value','delivery_days','delay_days']
cnum=list(Xd.select_dtypes('number').columns)
def cmet(mn,m,X,y):
    p=m.predict_proba(X)[:,1]; d=dict(ROC_AUC=float(roc_auc_score(y,p)),PR_AUC=float(average_precision_score(y,p)))
    if mn.startswith('Random'):
        tn,fp,fn,tp=confusion_matrix(y,(p>=0.64).astype(int)).ravel(); d.update(recall_at_064=tp/(tp+fn),specificity_at_064=tn/(tn+fp),F1_at_064=2*tp/(2*tp+fp+fn))
    return d
run_task('classification',cls_models,Xd,Xt,yt,[c for c in cnum if c!='is_late'],ccont,cmet,cls=True)
R=pd.DataFrame(rows); R.to_csv(O+'robustness_all_runs.csv',index=False); pd.DataFrame(sens).to_csv(O+'single_feature_sensitivity.csv',index=False)
print('total',round(time.time()-T0,1),'s',len(R),'rows')
