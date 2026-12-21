import json, os, warnings, io, contextlib, time
warnings.filterwarnings("ignore")
os.chdir('/home/claude/w'); os.environ['OUT_DIR']='/tmp/out_cls_xai'
nb=json.load(open('/mnt/user-data/uploads/classification__1_.ipynb'))
code={i:''.join(c['source']) for i,c in enumerate(nb['cells']) if c['cell_type']=='code'}
g={}
with contextlib.redirect_stdout(io.StringIO()):
    exec(code[1].replace('plt.show()','plt.close()'),g); exec(code[9],g)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
SEED=42
df=pd.read_csv('/home/claude/w/model_datasets/classification_dataset.csv'); split=pd.read_csv('/home/claude/w/model_datasets/classification_split_indices.csv')
assert len(split)==len(df) and split.row_index.is_unique
y_all=(df['satisfaction_binary']=='Negative').astype(int); X_all=df.drop(columns=['satisfaction_binary'])
dev=split.loc[split.split=='train','row_index'].values; te=split.loc[split.split=='test','row_index'].values
Xd,yd=X_all.iloc[dev].reset_index(drop=True),y_all.iloc[dev].reset_index(drop=True); Xt,yt=X_all.iloc[te].reset_index(drop=True),y_all.iloc[te].reset_index(drop=True)
PREP={'impute':'median','outlier':'none','scaling':'standard','features':'original','select_k':None,'pca':None}
RFP=dict(n_estimators=200,min_samples_leaf=20,max_features='sqrt',max_depth=None)
