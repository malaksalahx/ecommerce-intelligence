import sys,pickle,json; sys.path.insert(0,'/home/claude/w/xai')
exec(open('/home/claude/w/xai/setup_cls.py').read())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.inspection import partial_dependence
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
model=g['build_pipeline'](RandomForestClassifier(class_weight='balanced_subsample',random_state=SEED,n_jobs=1,**RFP),**PREP).fit(Xd,yd)
f=lambda D: model.predict_proba(D)[:,1]
D=pickle.load(open('/home/claude/w/xai/cls_shap.pkl','rb')); phi,base,fx,Xe,ye,phiB,cases=D['phi'],D['base'],D['fx'],D['Xe'],D['ye'],D['phiB'],D['cases']
cols=list(Xe.columns); O='/home/claude/w/xai/out_cls/'; stats={}; isnum=lambda s: pd.api.types.is_numeric_dtype(s)
P=pd.DataFrame(phi,columns=cols,index=Xe.index); R=P.iloc[4:]; XR=Xe.iloc[4:]; yR=ye.iloc[4:]; fR=fx[4:]   # random sample only for global statistics
ptest=f(Xt); thr=0.64
stats['refit_test_roc_auc']=round(roc_auc_score(yt,ptest),4); stats['refit_test_pr_auc']=round(average_precision_score(yt,ptest),4)
tn,fp,fn,tp=confusion_matrix(yt,(ptest>=thr).astype(int)).ravel(); stats['refit_at_thr_0.64']=dict(TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),recall=round(tp/(tp+fn),3),specificity=round(tn/(tn+fp),3),precision=round(tp/(tp+fp),3))
g_=R.abs().mean().sort_values(ascending=False); g_.rename('mean_abs_shap_score').to_csv(O+'global_importance.csv'); stats['top10']=g_.head(10).round(4).to_dict()
fig,ax=plt.subplots(figsize=(7,5)); g_.head(12)[::-1].plot.barh(ax=ax,color='#1c6a80'); ax.set_xlabel('mean |Shapley value| (change in predicted probability of a Negative review)'); ax.set_title('Global feature importance (500 test orders)'); plt.tight_layout(); plt.savefig(O+'figs/global_bar.png',dpi=120); plt.close()
top=list(g_.head(10).index); fig,ax=plt.subplots(figsize=(8,5.5))
for r,c in enumerate(top[::-1]):
    v=XR[c]
    if not isnum(v): v=v.map(R[c].groupby(XR[c]).mean())
    ax.scatter(R[c],np.full(len(R),r)+np.random.default_rng(0).uniform(-.25,.25,len(R)),c=v.rank(pct=True).values,cmap='coolwarm',s=8,alpha=.7)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top[::-1]); ax.axvline(0,color='k',lw=.6); ax.set_xlabel('Shapley value (contribution to P(Negative))'); ax.set_title('Summary plot (colour: feature value, low=blue, high=red)'); plt.tight_layout(); plt.savefig(O+'figs/summary_dots.png',dpi=120); plt.close()
# share of attribution carried by delivery features (prediction-timing caveat)
DEL=['delivery_days','delay_days','is_late']; stats['delivery_features_share_of_total_abs_shap']=round(float(R.abs()[DEL].sum().sum()/R.abs().sum().sum()),3)
# permutation importance (delta ROC-AUC) on 4000 test rows, independent of the Shapley sample
rs=np.random.RandomState(1); sub=rs.choice(len(Xt),4000,replace=False); Xs,ys=Xt.iloc[sub],yt.iloc[sub]; b0=roc_auc_score(ys,f(Xs)); pi={}
for c in cols:
    d=[]
    for r in range(3):
        Xp=Xs.copy(); Xp[c]=Xp[c].sample(frac=1,random_state=r).values; d.append(b0-roc_auc_score(ys,f(Xp)))
    pi[c]=np.mean(d)
pi=pd.Series(pi); stats['spearman_vs_permutation_importance']=round(spearmanr(g_.reindex(cols),pi.reindex(cols))[0],3)
pd.DataFrame({'mean_abs_shap':g_,'permutation_auc_drop':pi.reindex(g_.index)}).to_csv(O+'shap_vs_permutation.csv')
# stability
PB=pd.DataFrame(phiB,columns=cols,index=Xe.index[4:124]); PA=P.iloc[4:124]
stats['stability_global_spearman']=round(spearmanr(PA.abs().mean(),PB.abs().mean())[0],3)
stats['stability_local_pearson_median']=round(float(np.median([pearsonr(PA.iloc[i],PB.iloc[i])[0] for i in range(120)])),3)
stats['stability_top3_overlap_mean']=round(float(np.mean([len(set(PA.iloc[i].abs().nlargest(3).index)&set(PB.iloc[i].abs().nlargest(3).index))/3 for i in range(120)])),3)
# dependence + PDP for the top numeric non-binary features
nums=[c for c in g_.index if isnum(Xe[c]) and Xe[c].nunique()>2][:3]; stats['pdp_features']=nums
Xp_=Xd.sample(2500,random_state=0).astype({c:float for c in Xd.select_dtypes('number').columns})
fig,axs=plt.subplots(1,3,figsize=(14,4)); pc={}
for a,c in zip(axs,nums):
    pdv=partial_dependence(model,Xp_,[c],grid_resolution=25,kind='average',response_method='predict_proba'); gx=pdv['grid_values'][0]; gy=pdv['average'][0]
    a.scatter(XR[c],R[c],s=6,alpha=.25,color='#999',label='Shapley (each order)'); a.plot(gx,gy-gy.mean(),color='#c62828',label='PDP (centred)')
    q=np.unique(np.quantile(XR[c],np.linspace(0,1,12))); bins=pd.cut(XR[c],bins=q,include_lowest=True,duplicates='drop'); bm=R[c].groupby(bins,observed=True).mean(); bx=XR[c].groupby(bins,observed=True).mean()
    a.plot(bx,bm-bm.mean(),'o-',color='#1c6a80',label='mean Shapley by bin'); a.axhline(0,color='k',lw=.5); a.set_xlabel(c); a.set_ylabel('effect on P(Negative)')
    lo,hi=XR[c].quantile([.01,.99]); a.set_xlim(lo,hi); a.legend(fontsize=7)
    pc[c]=round(float(np.corrcoef(np.interp(bx,gx,gy-gy.mean()),bm-bm.mean())[0,1]),3)
plt.tight_layout(); plt.savefig(O+'figs/dependence_pdp.png',dpi=120); plt.close(); stats['pdp_vs_shap_correlation']=pc
# categorical effects
cat={}
for c in ['main_payment_type','customer_state']:
    t=R[c].groupby(XR[c]).agg(['mean','count']).rename(columns={'mean':'mean_shap','count':'n'}).sort_values('mean_shap'); t=t[t.n>=10]; cat[c]=t; t.to_csv(O+f'effect_{c}.csv')
t=cat['customer_state']; sel=pd.concat([t.head(5),t.tail(5)]); fig,ax=plt.subplots(figsize=(7,4.5)); sel['mean_shap'].plot.barh(ax=ax,color=['#2e7d32']*5+['#c62828']*5); ax.set_xlabel('mean Shapley value (probability), states with >=10 orders'); ax.set_title('Customer-state effect on P(Negative)'); plt.tight_layout(); plt.savefig(O+'figs/state_effect.png',dpi=120); plt.close()
# local cases
fig,axs=plt.subplots(2,2,figsize=(13,8)); loc=[]
for a,(title,k) in zip(axs.ravel(),cases.items()):
    i=list(cases).index(title); s=P.iloc[i].sort_values(key=abs,ascending=False); t8=s.head(8); rest=s.iloc[8:].sum()
    lab=[f"{c} = {Xe.iloc[i][c] if not isnum(Xe[c]) else round(float(Xe.iloc[i][c]),2)}" for c in t8.index]+[f'other {len(cols)-8} features']; vals=list(t8.values)+[rest]
    a.barh(range(len(vals))[::-1],vals,color=['#c62828' if v>0 else '#2e7d32' for v in vals]); a.set_yticks(range(len(vals))[::-1]); a.set_yticklabels(lab,fontsize=8); a.axvline(0,color='k',lw=.6)
    a.set_title(f"{title}\nbase {base:.2f} + sum = P(Negative) {fx[i]:.2f} | actual {'Negative' if ye.iloc[i]==1 else 'Positive'} | threshold {thr}",fontsize=8.5)
    for c,v in zip(list(t8.index)+['other'],vals): loc.append({'case':title,'feature':c,'value':(Xe.iloc[i][c] if c!='other' else ''),'shapley':round(v,4),'predicted_P_negative':round(fx[i],3),'actual':int(ye.iloc[i]),'base':round(base,3)})
plt.tight_layout(); plt.savefig(O+'figs/local_cases.png',dpi=120); plt.close(); pd.DataFrame(loc).to_csv(O+'local_cases.csv',index=False)
# what separates negative from positive reviews
cmp_=R[top[:8]].groupby(yR.values).mean().T; cmp_.columns=['Positive reviews (mean Shapley)','Negative reviews (mean Shapley)']; cmp_.round(3).to_csv(O+'shap_by_true_class.csv')
# faithfulness (deletion) test
bgD=Xd.sample(10,random_state=3).reset_index(drop=True); rngd=np.random.default_rng(5); order=np.argsort(-R.abs().values,axis=1)
n=150; XE=XR.iloc[:n]; fE=fR[:n]
def removed(sel):
    rows=[]
    for i in range(n):
        for b in range(len(bgD)):
            r=XE.iloc[i].copy()
            for j in sel[i]: r[cols[j]]=bgD.iloc[b][cols[j]]
            rows.append(r)
    return f(pd.DataFrame(rows).astype(XE.dtypes.to_dict())).reshape(n,len(bgD)).mean(1)
res=[]
for k in [1,2,3,4,6,8]:
    res.append({'k_features_removed':k,'top_k_by_shap':np.abs(removed([order[i,:k] for i in range(n)])-fE).mean(),'random_k':np.abs(removed([rngd.choice(len(cols),k,replace=False) for i in range(n)])-fE).mean(),'bottom_k_by_shap':np.abs(removed([order[i,-k:] for i in range(n)])-fE).mean()})
dele=pd.DataFrame(res); dele.round(4).to_csv(O+'deletion_test.csv',index=False)
fig,ax=plt.subplots(figsize=(6,4))
for c_,l_,col in [('top_k_by_shap','remove top-k by Shapley','#c62828'),('random_k','remove k random','#777'),('bottom_k_by_shap','remove bottom-k by Shapley','#2e7d32')]: ax.plot(dele.k_features_removed,dele[c_],'o-',label=l_,color=col)
ax.set_xlabel('features replaced by background values (k)'); ax.set_ylabel('mean |change in P(Negative)|'); ax.legend(); ax.set_title('Faithfulness (deletion) test, 150 orders'); plt.tight_layout(); plt.savefig(O+'figs/deletion.png',dpi=120); plt.close()
stats['deletion']=dele.round(4).to_dict('records'); stats['efficiency_max_error']=float(abs(base+phi.sum(1)-fx).max()); stats['base_value']=round(base,4); stats['explain_time_s_per_order']=round(D['tA']/504,3)
stats['mean_pred_prob_test']=round(float(ptest.mean()),3); stats['true_neg_rate_test']=round(float(yt.mean()),3)
json.dump(stats,open(O+'stats.json','w'),indent=1,default=str)
print(json.dumps({k:v for k,v in stats.items() if k!='deletion'},indent=1,default=str)); print(dele.round(4).to_string(index=False)); print(cmp_.round(3).to_string())
for c in cat: print(cat[c].round(3).head(3).to_string(), '\n', cat[c].round(3).tail(3).to_string())
