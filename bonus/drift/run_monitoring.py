import sys, json, warnings, numpy as np, pandas as pd, joblib
sys.path.insert(0, '/home/claude/w/api'); sys.path.insert(0, '/home/claude/w/drift'); warnings.filterwarnings('ignore')
import ml_pipelines  # noqa  (needed to unpickle)
from drift_monitor import *
from sklearn.metrics import roc_auc_score, average_precision_score
D = '/home/claude/w/model_datasets'; O = '/home/claude/w/drift/'; rng = np.random.default_rng(42)
REF = (201701, 201712); MON = [201801 + i for i in range(8)]; EXCL = ['purchase_year', 'purchase_month']; STATS = {}
models = {'regression': joblib.load('/home/claude/w/api/models/regression.joblib'), 'classification': joblib.load('/home/claude/w/api/models/classification.joblib')}
def load(task):
    df = pd.read_csv(f'{D}/{task}_dataset.csv'); sp = pd.read_csv(f'{D}/{task}_split_indices.csv'); df['ym'] = df.purchase_year * 100 + df.purchase_month; df['is_test'] = df.index.isin(sp.loc[sp.split == 'test', 'row_index'])
    if task == 'regression': df['y'] = df.delivery_days; feats = [c for c in df.columns if c not in ('delivery_days', 'ym', 'is_test', 'y')]
    else: df['y'] = (df.satisfaction_binary == 'Negative').astype(int); feats = [c for c in df.columns if c not in ('satisfaction_binary', 'ym', 'is_test', 'y')]
    return df, feats
def boot(fn, y, p, n=300):
    idx = rng.integers(0, len(y), (n, len(y))); v = [fn(y[i], p[i]) for i in idx]; return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))); auc = lambda y, p: float(roc_auc_score(y, p))
for task in ('regression', 'classification'):
    df, feats = load(task); mf = [f for f in feats if f not in EXCL]; m = models[task]
    ref = df[(df.ym >= REF[0]) & (df.ym <= REF[1])]; ref_in = ref; ref_te = ref[ref.is_test]
    pred = lambda d: m.predict(d[feats]) if task == 'regression' else m.predict_proba(d[feats])[:, 1]
    # ---- input drift per month (all orders; inputs need no labels) ----
    rows = []
    for ym in MON:
        cur = df[df.ym == ym]; fd = feature_drift(ref_in, cur, mf); fd['month'] = ym; fd['n'] = len(cur); rows.append(fd)
    inp = pd.concat(rows); inp.to_csv(O + f'{task}_input_drift_by_month.csv', index=False); piv = inp.pivot(index='feature', columns='month', values='psi')
    # ---- model-based monitoring on out-of-sample (test) orders ----
    ref_p = pred(ref_te); ref_y = ref_te.y.values; ref_edges = bin_edges(pd.Series(ref_p)); perf = []
    if task == 'regression': rm, rl, rh = rmse(ref_y, ref_p), *boot(rmse, ref_y, ref_p)
    else: rm, rl, rh = auc(ref_y, ref_p), *boot(auc, ref_y, ref_p); ref_flag = float((ref_p >= .64).mean())
    for ym in MON:
        cur = df[(df.ym == ym) & df.is_test]; p = pred(cur); y = cur.y.values; r = {'month': ym, 'n_test_orders': len(cur), 'mean_prediction': float(p.mean()), 'mean_actual': float(y.mean()), 'prediction_psi': psi_continuous(pd.Series(ref_p), pd.Series(p), ref_edges)}
        if task == 'regression': r.update(rmse=rmse(y, p), mae=float(np.mean(abs(y - p))), r2=float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)), **dict(zip(['rmse_lo', 'rmse_hi'], boot(rmse, y, p))))
        else: r.update(roc_auc=auc(y, p), pr_auc=float(average_precision_score(y, p)), **dict(zip(['auc_lo', 'auc_hi'], boot(auc, y, p))), flagged_rate=float((p >= .64).mean()), negative_rate=float(y.mean()))
        perf.append(r)
    perf = pd.DataFrame(perf); perf.to_csv(O + f'{task}_performance_by_month.csv', index=False)
    STATS[task] = {'reference': {'rows_all': int(len(ref_in)), 'rows_test': int(len(ref_te)), 'metric': rm, 'metric_ci': [rl, rh], 'mean_actual': float(ref_y.mean()), **({} if task == 'regression' else {'flag_rate': ref_flag, 'negative_rate': float(ref_y.mean())})}}
    # ---- alert rules ----
    al = []
    for _, r in perf.iterrows():
        ym = int(r.month); fs = inp[inp.month == ym]; red = fs[fs.psi >= PSI_RED].feature.tolist(); amb = fs[(fs.psi >= PSI_AMBER) & (fs.psi < PSI_RED)].feature.tolist()
        if task == 'regression': pf = 'red' if r.rmse > 1.10 * rm else ('amber' if r.rmse > 1.05 * rm else 'green'); extra = {}
        else:
            pf = 'red' if r.roc_auc < rm - 0.03 else ('amber' if r.roc_auc < rm - 0.015 else 'green'); rel = r.flagged_rate / ref_flag - 1; extra = {'flag_rate_change': rel, 'flag_rate_status': 'red' if abs(rel) > .30 else ('amber' if abs(rel) > .15 else 'green')}
        pr = status(r.prediction_psi); lv = ['green', 'amber', 'red']; overall = lv[max(lv.index(x) for x in [('red' if red else ('amber' if amb else 'green')), pf, pr] + ([extra['flag_rate_status']] if extra else []))]
        al.append({'month': ym, 'red_input_features': ', '.join(red) or '-', 'amber_input_features': ', '.join(amb) or '-', 'performance_status': pf, 'prediction_drift_status': pr, **extra, 'overall': overall})
    al = pd.DataFrame(al); al.to_csv(O + f'{task}_alerts.csv', index=False); print(task); print(al.to_string(index=False)); print(perf.round(3).to_string(index=False))
    STATS[task]['piv_max_psi'] = {str(k): float(v) for k, v in piv.max().items()}; STATS[task]['top_features_by_max_psi'] = piv.max(axis=1).sort_values(ascending=False).head(6).round(3).to_dict()
# ---- detector validation on regression: false alarms and injected drift ----
df, feats = load('regression'); mf = [f for f in feats if f not in EXCL]; m = models['regression']; ref = df[(df.ym >= REF[0]) & (df.ym <= REF[1])]; R_tr, R_te = ref[~ref.is_test], ref[ref.is_test]
N = 1200; reps = 30; fa = []
for _ in range(reps):
    cur = R_te.sample(N, random_state=int(rng.integers(1e9))); fd = feature_drift(R_tr, cur, mf); fa.append({'max_psi': fd.psi.max(), 'n_amber': int((fd.psi >= PSI_AMBER).sum()), 'n_red': int((fd.psi >= PSI_RED).sum())})
fa = pd.DataFrame(fa); STATS['false_alarm'] = {'reps': reps, 'sample_size': N, 'max_psi_median': float(fa.max_psi.median()), 'max_psi_max': float(fa.max_psi.max()), 'share_reps_with_amber': float((fa.n_amber > 0).mean()), 'share_reps_with_red': float((fa.n_red > 0).mean())}
sd = R_tr[mf].std(numeric_only=True); scen = []
def inject(cur, kind, mag):
    c = cur.copy()
    if kind == 'estimated_delivery_days shift': c['estimated_delivery_days'] = (c.estimated_delivery_days + mag * sd['estimated_delivery_days']).clip(lower=0)
    elif kind == 'freight cost scale':
        c['total_freight'] *= mag; c['avg_freight_per_item'] *= mag; c['freight_to_price_ratio'] *= mag
    elif kind == 'customer_state remix to AM': c.loc[c.sample(frac=mag, random_state=1).index, 'customer_state'] = 'AM'
    return c
feat_of = {'estimated_delivery_days shift': 'estimated_delivery_days', 'freight cost scale': 'total_freight', 'customer_state remix to AM': 'customer_state'}
mags = {'estimated_delivery_days shift': [0.1, 0.25, 0.5, 1.0], 'freight cost scale': [1.1, 1.25, 1.5, 2.0], 'customer_state remix to AM': [0.05, 0.10, 0.20, 0.40]}
for kind, ms in mags.items():
    for mag in ms:
        ps, rs, base = [], [], []
        for k in range(20):
            cur = R_te.sample(N, random_state=1000 + k); c = inject(cur, kind, mag); fd = feature_drift(R_tr, c, mf).set_index('feature'); ps.append(fd.loc[feat_of[kind], 'psi'])
            rs.append(rmse(c.y.values, m.predict(c[feats]))); base.append(rmse(cur.y.values, m.predict(cur[feats])))
        ps = np.array(ps); scen.append({'drift': kind, 'magnitude': mag, 'median_psi': float(np.median(ps)), 'detected_amber': float((ps >= PSI_AMBER).mean()), 'detected_red': float((ps >= PSI_RED).mean()), 'rmse_change_pct': float((np.mean(rs) / np.mean(base) - 1) * 100)})
scen = pd.DataFrame(scen); scen.to_csv(O + 'injected_drift_validation.csv', index=False); print(scen.round(3).to_string(index=False)); print(json.dumps(STATS['false_alarm'], indent=1))
json.dump(STATS, open(O + 'stats.json', 'w'), indent=1, default=float)
