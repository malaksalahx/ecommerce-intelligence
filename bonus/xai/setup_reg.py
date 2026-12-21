import json, os, warnings, sys, io, contextlib
warnings.filterwarnings("ignore")
os.chdir('/home/claude/w'); os.environ['OUT_DIR']='/tmp/out_xai'
nb=json.load(open('05b_regression_experiments_evaluation.ipynb'))
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
g={}
with contextlib.redirect_stdout(io.StringIO()):
    for k in range(3): exec(code[k].replace('plt.show()','plt.close()'),g)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H
CHOSEN=dict(feat="plus",cap="none",scaler="none",impute=None,pca=None,select=None)
bp=dict(min_samples_leaf=50,max_leaf_nodes=63,learning_rate=0.05,l2_regularization=10.0)
Xd,yd,Xt,yt=g['X_dev'],g['y_dev'],g['X_test'],g['y_test']
model=g['make_pipe'](H(early_stopping=True,n_iter_no_change=20,max_iter=600,random_state=42,**bp),**CHOSEN).fit(Xd,yd)
