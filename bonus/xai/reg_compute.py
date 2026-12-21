import sys,time,pickle; sys.path.insert(0,'.')
exec(open('setup_reg.py').read())
from shapley import perm_shap
rng=np.random.default_rng(42)
idx=rng.choice(len(Xt),500,replace=False); Xe=Xt.iloc[idx]; ye=yt.iloc[idx]
bgA=Xd.sample(50,random_state=42); bgB=Xd.sample(50,random_state=7)
t=time.time(); phi,base,fx=perm_shap(model.predict,Xe,bgA,n_pairs=6,seed=42); tA=time.time()-t
print("main run",round(tA,1),"s | efficiency err",abs(base+phi.sum(1)-fx).max(),flush=True)
t=time.time(); phiB,baseB,_=perm_shap(model.predict,Xe.iloc[:120],bgB,n_pairs=6,seed=7); tB=time.time()-t
print("stability run",round(tB,1),"s",flush=True)
pickle.dump(dict(idx=idx,Xe=Xe,ye=ye,phi=phi,base=base,fx=fx,phiB=phiB,baseB=baseB,bgA=bgA,bgB=bgB,tA=tA,tB=tB),open('reg_shap.pkl','wb'))
