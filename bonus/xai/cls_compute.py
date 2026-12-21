import sys,time,pickle; sys.path.insert(0,'/home/claude/w/xai')
exec(open('/home/claude/w/xai/setup_cls.py').read())
from shapley import perm_shap
model=g['build_pipeline'](RandomForestClassifier(class_weight='balanced_subsample',random_state=SEED,n_jobs=1,**RFP),**PREP).fit(Xd,yd)
f=lambda D: model.predict_proba(D)[:,1]
p=f(Xt); yv=yt.values
cases={'Negative review, confidently flagged (true positive)':int(np.where(yv==1)[0][np.argmax(p[yv==1])]),
       'Negative review, missed by the model (false negative)':int(np.where(yv==1)[0][np.argmin(p[yv==1])]),
       'Positive review, wrongly flagged (false positive)':int(np.where(yv==0)[0][np.argmax(p[yv==0])]),
       'Positive review, typical (true negative)':int(np.where(yv==0)[0][np.argsort(p[yv==0])[int(.5*(yv==0).sum())]])}
rng=np.random.default_rng(42); ridx=rng.choice(len(Xt),500,replace=False)
idx=np.concatenate([list(cases.values()),ridx]); Xe=Xt.iloc[idx]; ye=yt.iloc[idx]
bgA=Xd.sample(50,random_state=42); bgB=Xd.sample(50,random_state=7)
t=time.time(); phi,base,fx=perm_shap(f,Xe,bgA,n_pairs=6,seed=42); tA=time.time()-t
print("main",round(tA,1),"s | eff err",abs(base+phi.sum(1)-fx).max(),"| base",round(base,3),flush=True)
t=time.time(); phiB,baseB,_=perm_shap(f,Xe.iloc[4:124],bgB,n_pairs=6,seed=7); tB=time.time()-t; print("stab",round(tB,1),flush=True)
pickle.dump(dict(cases=cases,idx=idx,Xe=Xe,ye=ye,phi=phi,base=base,fx=fx,phiB=phiB,baseB=baseB,tA=tA,tB=tB,test_auc=None),open('/home/claude/w/xai/cls_shap.pkl','wb'))
