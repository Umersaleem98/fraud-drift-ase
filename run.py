"""Reproducible Sparkov benchmark. Run python run.py --help."""
from pathlib import Path
import argparse,hashlib,json,time,platform,sys,urllib.request,zipfile
import numpy as np
import pandas as pd
from collections import deque
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,confusion_matrix,roc_curve
import joblib
ROOT=Path(__file__).resolve().parent
def save(name,obj):
 p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,default=str))
def download():
 dest=ROOT/'data/raw';dest.mkdir(parents=True,exist_ok=True)
 z=dest/'sparkov.zip'
 if not z.exists():
  print('Downloading original Kaggle archive',flush=True)
  req=urllib.request.Request('https://www.kaggle.com/api/v1/datasets/download/kartik2112/fraud-detection',headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(req,timeout=120) as r,z.open('wb') as out:
   import shutil;shutil.copyfileobj(r,out)
 with zipfile.ZipFile(z) as a:
  for name in ['fraudTrain.csv','fraudTest.csv']:
   matches=[x for x in a.namelist() if Path(x).name==name]
   if len(matches)!=1:raise ValueError(f'Missing/ambiguous {name}')
   with a.open(matches[0]) as s,(dest/name).open('wb') as o:
    import shutil;shutil.copyfileobj(s,o)
 save('data/source.json',{'dataset':'Kartik Shenoy / Sparkov simulated transactions','url':'https://www.kaggle.com/datasets/kartik2112/fraud-detection','synthetic':True,'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')}})
def features(df):
 """Strict earlier-event features; process timestamp ties before updating state."""
 df=df.sort_values(['timestamp','trans_num'],kind='stable').reset_index(drop=True)
 amt=np.log1p(df.amt.to_numpy()); ts=df.timestamp.astype('int64').to_numpy()//10**9
 cards=df.cc_num.astype(str).to_numpy();out=np.zeros((len(df),5),dtype=np.float32)
 state={}
 for _,idx in df.groupby('timestamp',sort=False).indices.items():
  pending=[]
  for i in idx:
   q5,q60,last=state.setdefault(cards[i],(deque(),deque(),None))
   for q,h in [(q5,300),(q60,3600)]:
    while q and q[0][0]<ts[i]-h:q.popleft()
   out[i]=[len(q5),np.mean([x[1] for x in q5]) if q5 else 0,len(q60),np.mean([x[1] for x in q60]) if q60 else 0,np.log1p(ts[i]-last) if last is not None else 0]
   pending.append(i)
  for i in pending:
   q5,q60,last=state[cards[i]];q5.append((ts[i],amt[i]));q60.append((ts[i],amt[i]));state[cards[i]]=(q5,q60,ts[i])
 x=pd.DataFrame(out,columns=['count_5m','mean_log_amt_5m','count_60m','mean_log_amt_60m','log_gap'])
 x['log_amount']=amt
 hour=df.timestamp.dt.hour+df.timestamp.dt.minute/60
 x['hour_sin']=np.sin(hour*2*np.pi/24);x['hour_cos']=np.cos(hour*2*np.pi/24)
 x['weekday']=df.timestamp.dt.dayofweek.astype(float);x['category']=df.category.fillna('UNKNOWN').astype(str)
 return df,x
def threshold(y,p):
 f,t,ths=roc_curve(y,p)
 good=np.flatnonzero(f<=.01)
 # maximize TPR and prefer highest threshold among ties
 j=good[np.argmax(t[good])]
 return float(ths[j])
def metrics(y,p,th):
 yh=p>=th;tn,fp,fn,tp=confusion_matrix(y,yh,labels=[0,1]).ravel()
 return {'average_precision':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),'precision':precision_score(y,yh,zero_division=0),'recall':recall_score(y,yh,zero_division=0),'f1':f1_score(y,yh,zero_division=0),'fpr':fp/max(1,fp+tn),'threshold':th,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
def train(limit=0):
 if limit:raise ValueError("Partial-prefix runs are not supported; use the full prespecified chronological dataset.")
 raw=ROOT/'data/raw'
 if not (raw/'fraudTrain.csv').exists():download()
 dfs=[]
 cols=['trans_date_trans_time','cc_num','amt','category','is_fraud','trans_num']
 for f in ['fraudTrain.csv','fraudTest.csv']:
  t=pd.read_csv(raw/f,usecols=cols,dtype={'cc_num':str})
  t['source']=f;t['timestamp']=pd.to_datetime(t.pop('trans_date_trans_time'));dfs.append(t)
 train0,test0=dfs
 if train0.timestamp.max()>=test0.timestamp.min():raise ValueError('Source periods overlap; require prespecified corrected split.')
 combined=pd.concat(dfs,ignore_index=True).drop_duplicates('trans_num')
 if limit:combined=combined.groupby('source',group_keys=False).apply(lambda a:a.sort_values('timestamp').head(limit),include_groups=False).reset_index().drop(columns=['level_1'],errors='ignore')
 df,x=features(combined)
 cut=train0.timestamp.quantile(.8)
 fit=(df.source=='fraudTrain.csv')&(df.timestamp<cut); val=(df.source=='fraudTrain.csv')&(df.timestamp>=cut);test=df.source=='fraudTest.csv'
 y=df.is_fraud.to_numpy(dtype=int)
 manifest={'rows':len(df),'features':list(x),'cut':cut,'partitions':{}}
 for n,m in [('fit',fit),('validation',val),('test',test)]:
  manifest['partitions'][n]={'rows':int(m.sum()),'positives':int(y[m].sum()),'prevalence':float(y[m].mean()),'start':df.loc[m,'timestamp'].min(),'end':df.loc[m,'timestamp'].max()}
 save('results/split_manifest.json',manifest);print(manifest,flush=True)
 num=list(x.select_dtypes('number').columns)
 enc=ColumnTransformer([('n',make_pipeline(SimpleImputer(),StandardScaler()),num),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['category'])],sparse_threshold=0)
 a=enc.fit_transform(x.loc[fit]).astype('float32');v=enc.transform(x.loc[val]).astype('float32');z=enc.transform(x.loc[test]).astype('float32')
 candidates=[]
 for weight in [None,'balanced']:
  for c in [.01,.1,1.]:
   candidates.append((f'logistic_C{c}_{weight}',LogisticRegression(C=c,class_weight=weight,max_iter=400,random_state=42)))
 for leaves in [15,31]:
  for l2 in [1.,10.]:
   candidates.append((f'hist_leaves{leaves}_l2{l2}',HistGradientBoostingClassifier(max_leaf_nodes=leaves,l2_regularization=l2,max_iter=150,learning_rate=.1,early_stopping=False,random_state=42)))
 trials=[];best={};models={}
 for name,m in candidates:
  t=time.perf_counter();m.fit(a,y[fit]);elapsed=time.perf_counter()-t
  pred=m.predict_proba(v)[:,1];ap=average_precision_score(y[val],pred);th=threshold(y[val],pred)
  trials.append({'name':name,'fit_seconds':elapsed,**metrics(y[val],pred,th)})
  family='logistic' if name.startswith('logistic') else 'hist_gradient_boosting'
  if family not in best or ap>best[family]['validation_ap']:
   best[family]={'name':name,'validation_ap':ap,'threshold':th,'fit_seconds':elapsed};models[family]=m
  print('TRIAL',name,'validation AP',ap,flush=True)
 pd.DataFrame(trials).to_csv(ROOT/'results/tuning.csv',index=False)
 results=[]
 for family,m in models.items():
  record={'family':family,**best[family],**metrics(y[test],m.predict_proba(z)[:,1],best[family]['threshold'])}
  # CPU model-only microbenchmark, no service latency claim
  latency=[]
  for _ in range(100):m.predict_proba(z[:1])
  for i in range(min(1000,len(z))):
   t=time.perf_counter_ns();m.predict_proba(z[i:i+1]);latency.append((time.perf_counter_ns()-t)/1e6)
  record['model_only_p50_ms']=float(np.percentile(latency,50));record['model_only_p99_ms']=float(np.percentile(latency,99))
  folder=ROOT/'models';folder.mkdir(exist_ok=True)
  joblib.dump({'encoder':enc,'model':m,'threshold':best[family]['threshold'],'features':list(x),'manifest':manifest},folder/(family+'.joblib'))
  pred=m.predict_proba(z)[:,1]
  pd.DataFrame({'id':df.loc[test,'trans_num'].values,'timestamp':df.loc[test,'timestamp'].values,'y':y[test],'score':pred}).to_csv(ROOT/'results'/f'{family}_predictions.csv',index=False)
  results.append(record)
 save('results/test_metrics.json',results)
 save('results/environment.json',{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':__import__('sklearn').__version__,'test_use':'once after family selection; not used for hyperparameter tuning','scope':'offline chronological model benchmark; no distributed service measurements'})
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from sklearn.metrics import PrecisionRecallDisplay
 fig,ax=plt.subplots()
 for family,m in models.items():PrecisionRecallDisplay.from_predictions(y[test],m.predict_proba(z)[:,1],name=family,ax=ax)
 ax.set_title('Untouched chronological Sparkov test partition');fig.tight_layout();fig.savefig(ROOT/'results/precision_recall.png',dpi=180);plt.close(fig)
 print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['download','train']);p.add_argument('--limit',type=int,default=0,help='Reserved; full dataset is default')
 args=p.parse_args()
 if args.command=='download':download()
 else:train(args.limit)
