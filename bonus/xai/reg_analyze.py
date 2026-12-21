import sys,pickle,json; sys.path.insert(0,'/home/claude/w/xai')
exec(open('/home/claude/w/xai/setup_reg.py').read())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.inspection import partial_dependence
D=pickle.load(open('/home/claude/w/xai/reg_shap.pkl','rb')); phi,base,fx,Xe,ye,phiB=D['phi'],D['base'],D['fx'],D['Xe'],D['ye'],D['phiB']
cols=list(Xe.columns); O='/home/claude/w/xai/out_reg/'; stats={}
P=pd.DataFrame(phi,columns=cols,index=Xe.index)
# ---- global importance
g=P.abs().mean().sort_values(ascending=False); g.rename('mean_abs_shap_days').to_csv(O+'global_importance.csv')
stats['top10']=g.head(10).round(3).to_dict()
fig,ax=plt.subplots(figsize=(7,5)); g.head(12)[::-1].plot.barh(ax=ax,color='#1c6a80'); ax.set_xlabel('mean |Shapley value| (days)'); ax.set_title('Global feature importance (500 test orders)'); plt.tight_layout(); plt.savefig(O+'figs/global_bar.png',dpi=120); plt.close()
# ---- summary dot plot
top=list(g.head(10).index); fig,ax=plt.subplots(figsize=(8,5.5))
for r,c in enumerate(top[::-1]):
    v=Xe[c]; 
    if not pd.api.types.is_numeric_dtype(v): v=v.map(P[c].groupby(Xe[c]).mean())   # states coloured by their mean contribution
    z=(v.rank(pct=True)).values
    ax.scatter(P[c],np.full(len(P),r)+np.random.default_rng(0).uniform(-.25,.25,len(P)),c=z,cmap='coolwarm',s=8,alpha=.7)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top[::-1]); ax.axvline(0,color='k',lw=.6); ax.set_xlabel('Shapley value = contribution to predicted delivery days'); ax.set_title('Summary plot (colour: feature value, low=blue, high=red)')
plt.tight_layout(); plt.savefig(O+'figs/summary_dots.png',dpi=120); plt.close()
# ---- agreement with permutation importance (computed on same 500, RMSE increase)
rng=np.random.default_rng(1); base_rmse=np.sqrt(np.mean((ye-model.predict(Xe))**2)); pi={}
for c in cols:
    inc=[]
    for r in range(3):
        Xp=Xe.copy(); Xp[c]=Xp[c].sample(frac=1,random_state=r).values; inc.append(np.sqrt(np.mean((ye-model.predict(Xp))**2))-base_rmse)
    pi[c]=np.mean(inc)
pi=pd.Series(pi); rho=spearmanr(g.reindex(cols),pi.reindex(cols))[0]; stats['spearman_vs_permutation_importance']=round(rho,3)
pd.DataFrame({'mean_abs_shap':g,'permutation_rmse_increase':pi.reindex(g.index)}).to_csv(O+'shap_vs_permutation.csv')
# ---- stability (different background sample and seed), 120 orders
PB=pd.DataFrame(phiB,columns=cols,index=Xe.index[:120]); gA=P.iloc[:120].abs().mean(); gB=PB.abs().mean()
stats['stability_global_spearman']=round(spearmanr(gA,gB)[0],3)
stats['stability_local_pearson_median']=round(float(np.median([pearsonr(P.iloc[i],PB.iloc[i])[0] for i in range(120)])),3)
stats['stability_top3_overlap_mean']=round(float(np.mean([len(set(P.iloc[i].abs().nlargest(3).index)&set(PB.iloc[i].abs().nlargest(3).index))/3 for i in range(120)])),3)
# ---- dependence plots
fig,axs=plt.subplots(1,3,figsize=(14,4))
for a,c,lab in zip(axs,['estimated_delivery_days','purchase_month','avg_freight_per_item'],['estimated_delivery_days','purchase_month','avg_freight_per_item']):
    a.scatter(Xe[c],P[c],s=8,alpha=.5,color='#1c6a80'); a.axhline(0,color='k',lw=.6); a.set_xlabel(lab); a.set_ylabel('Shapley value (days)')
    if c=='avg_freight_per_item': a.set_xlim(0,Xe[c].quantile(.98))
plt.tight_layout(); plt.savefig(O+'figs/dependence.png',dpi=120); plt.close()
st=P['customer_state'].groupby(Xe['customer_state']).agg(['mean','count']).rename(columns={'mean':'mean_shap_days','count':'n'}).sort_values('mean_shap_days'); st.to_csv(O+'state_effect.csv')
s2=st[st.n>=8]; fig,ax=plt.subplots(figsize=(7,5)); pd.concat([s2.head(6),s2.tail(6)])['mean_shap_days'].plot.barh(ax=ax,color=['#2e7d32']*6+['#c62828']*6); ax.set_xlabel('mean Shapley value (days), states with >=8 orders in the sample'); ax.set_title('State effect on predicted delivery time'); plt.tight_layout(); plt.savefig(O+'figs/state_effect.png',dpi=120); plt.close()
# ---- PDP cross-check (independent global-effect method)
Xs=Xd.sample(3000,random_state=0).astype({c:float for c in Xd.select_dtypes('number').columns}); fig,axs=plt.subplots(1,3,figsize=(14,4)); pdp_corr={}
for a,c in zip(axs,['estimated_delivery_days','purchase_month','avg_freight_per_item']):
    pd_=partial_dependence(model,Xs,[c],grid_resolution=25,kind='average'); gx=pd_['grid_values'][0]; gy=pd_['average'][0]
    a.plot(gx,gy-gy.mean(),label='PDP (sklearn)',color='#c62828')
    bins=pd.cut(Xe[c],bins=np.unique(np.quantile(Xe[c],np.linspace(0,1,12))),include_lowest=True,duplicates='drop'); bm=P[c].groupby(bins,observed=True).mean(); bx=Xe[c].groupby(bins,observed=True).mean()
    a.plot(bx,bm-bm.mean(),'o-',label='mean Shapley by bin',color='#1c6a80'); a.set_xlabel(c); a.set_ylabel('effect (days, centred)'); a.legend()
    pdp_corr[c]=round(float(np.corrcoef(np.interp(bx,gx,gy-gy.mean()),bm-bm.mean())[0,1]),3)
    if c=='avg_freight_per_item': a.set_xlim(0,Xe[c].quantile(.98))
plt.tight_layout(); plt.savefig(O+'figs/pdp_vs_shap.png',dpi=120); plt.close(); stats['pdp_vs_shap_correlation']=pdp_corr
# ---- local explanations
err=(ye.values-fx); pick={'Typical fast order, well predicted':np.argmin(np.abs(ye.values-fx)+np.where(ye.values<8,0,99)),
 'Slow order, under-predicted (largest error)':int(np.argmax(err)),'Over-predicted order':int(np.argmin(err)),'Order with a long estimated delivery time':int(np.argmax(Xe['estimated_delivery_days'].values))}
fig,axs=plt.subplots(2,2,figsize=(13,8)); loc=[]
for a,(title,i) in zip(axs.ravel(),pick.items()):
    s=P.iloc[i].sort_values(key=abs,ascending=False); top8=s.head(8); rest=s.iloc[8:].sum()
    lab=[f"{c} = {Xe.iloc[i][c] if not pd.api.types.is_numeric_dtype(Xe[c]) else round(float(Xe.iloc[i][c]),2)}" for c in top8.index]+['other 9 features']
    vals=list(top8.values)+[rest]; a.barh(range(len(vals))[::-1],vals,color=['#c62828' if v>0 else '#2e7d32' for v in vals]); a.set_yticks(range(len(vals))[::-1]); a.set_yticklabels(lab,fontsize=8); a.axvline(0,color='k',lw=.6)
    a.set_title(f"{title}\nbase {base:.1f} + sum = predicted {fx[i]:.1f} d | actual {ye.iloc[i]:.1f} d",fontsize=9)
    for c,v in zip(list(top8.index)+['other'],vals): loc.append({'case':title,'feature':c,'value':(Xe.iloc[i][c] if c!='other' else ''),'shapley_days':round(v,3),'predicted':round(fx[i],2),'actual':round(float(ye.iloc[i]),2),'base':round(base,2)})
plt.tight_layout(); plt.savefig(O+'figs/local_cases.png',dpi=120); plt.close(); pd.DataFrame(loc).to_csv(O+'local_cases.csv',index=False)
# ---- why are slow orders under-predicted
q=pd.qcut(ye,5,labels=['Q1 fastest','Q2','Q3','Q4','Q5 slowest']); qt=P.groupby(q.values,observed=True)[top[:6]].mean().round(2); qt['mean_actual']=ye.groupby(q.values,observed=True).mean().round(1); qt['mean_pred']=pd.Series(fx,index=ye.index).groupby(q.values,observed=True).mean().round(1); qt.to_csv(O+'shap_by_actual_quintile.csv')
# ---- faithfulness: deletion test
bgD=Xd.sample(10,random_state=3).reset_index(drop=True); rngd=np.random.default_rng(5); Ks=[1,2,3,4,6,8]; res=[]
absP=P.abs().values; order=np.argsort(-absP,axis=1)
def removed_pred(sel):             # sel: list of arrays of feature positions per instance
    rows=[]
    for i in range(len(Xe)):
        for b in range(len(bgD)):
            r=Xe.iloc[i].copy()
            for j in sel[i]: r[cols[j]]=bgD.iloc[b][cols[j]]
            rows.append(r)
    out=model.predict(pd.DataFrame(rows).astype(Xe.dtypes.to_dict())).reshape(len(Xe),len(bgD)).mean(1); return out
Xe_small=Xe.iloc[:200]; Xe_full=Xe; Xe=Xe_small; Pn=absP[:200]; order=order[:200]; fx_s=fx[:200]
for k in Ks:
    pr_top=removed_pred([order[i,:k] for i in range(200)]); pr_bot=removed_pred([order[i,-k:] for i in range(200)]); pr_rnd=removed_pred([rngd.choice(len(cols),k,replace=False) for i in range(200)])
    res.append({'k_features_removed':k,'top_k_by_shap':np.abs(pr_top-fx_s).mean(),'random_k':np.abs(pr_rnd-fx_s).mean(),'bottom_k_by_shap':np.abs(pr_bot-fx_s).mean()})
Xe=Xe_full; dele=pd.DataFrame(res); dele.round(3).to_csv(O+'deletion_test.csv',index=False)
fig,ax=plt.subplots(figsize=(6,4)); 
for c_,l_,col in [('top_k_by_shap','remove top-k by Shapley','#c62828'),('random_k','remove k random','#777'),('bottom_k_by_shap','remove bottom-k by Shapley','#2e7d32')]: ax.plot(dele.k_features_removed,dele[c_],'o-',label=l_,color=col)
ax.set_xlabel('features replaced by background values (k)'); ax.set_ylabel('mean |change in prediction| (days)'); ax.legend(); ax.set_title('Faithfulness (deletion) test, 200 orders'); plt.tight_layout(); plt.savefig(O+'figs/deletion.png',dpi=120); plt.close()
stats['deletion']=dele.round(3).to_dict('records'); stats['efficiency_max_error']=float(abs(base+phi.sum(1)-fx).max()); stats['base_value']=round(base,3)
stats['explain_time_s_per_order']=round(D['tA']/500,3); stats['n_explained']=500; stats['background']=50; stats['orderings']=12
json.dump(stats,open(O+'stats.json','w'),indent=1,default=str)
print(json.dumps(stats,indent=1,default=str)); print(qt.to_string())
