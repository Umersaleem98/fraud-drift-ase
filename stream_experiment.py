"""Controlled delayed-label prototype; deliberately not a Kafka/Flink benchmark."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score,roc_curve
from scipy.special import expit
from run import ROOT,save,metrics,threshold
def make_stream(seed,n=120000):
 r=np.random.default_rng(seed);x=r.normal(size=(n,8));old=np.array([4.,0,0,0,0,0,0,0]);new=np.array([2.,4*np.sin(np.pi/3),0,0,0,0,0,0])
 # Equal-norm Gaussian rotation preserves expected prevalence approximately.
 prob=expit((x*old).sum(1)-11.0);prob[27000:]=expit((x[27000:]*new).sum(1)-11.0)
 return x,r.binomial(1,prob)
class Detector:
 def __init__(self,kind):self.kind=kind;self.hist=[];self.k=0;self.p=0.;self.ps=1e9;self.pmin=0.;self.smin=0.;self.S=0.;self.M=0.;self.alarms=0
 def add(self,e):
  self.k+=1
  if self.kind=='window':
   self.hist.append(e)
   if len(self.hist)>4096:self.hist=self.hist[-4096:]
   if self.k%32 or len(self.hist)<256:return False
   ar=np.asarray(self.hist);cuts=np.arange(128,len(ar)-127);cs=np.cumsum(ar)
   delta=(cs[-1]-cs[cuts-1])/(len(ar)-cuts)-cs[cuts-1]/cuts
   eps=np.sqrt(.5*(1/cuts+1/(len(ar)-cuts))*np.log(len(cuts)/.002))
   flag=bool(np.any(delta>eps))
   if flag:self.hist=self.hist[int(cuts[np.argmax(delta-eps)]):]
   return flag
  self.p+=(e-self.p)/self.k;s=np.sqrt(self.p*(1-self.p)/self.k)
  if self.k<128:return False
  if self.kind=='ddm':
   if self.p+s<self.ps:self.ps=self.p+s;self.pmin=self.p;self.smin=s
   flag=self.p+s>self.pmin+3*self.smin
  else:
   self.S+=e-self.p-.005;self.M=min(self.M,self.S);flag=self.S-self.M>20.
  if flag:self.__init__(self.kind)
  return bool(flag)
def run(seed,policy,kind):
 x,y=make_stream(seed);initial,iy=make_stream(seed+1000,20000)
 enc_mean=initial.mean(0);enc_std=initial.std(0)
 x=(x-enc_mean)/enc_std;initial=(initial-enc_mean)/enc_std
 m=SGDClassifier(loss='log_loss',alpha=.0001,learning_rate='constant',eta0=.01,random_state=seed)
 weights=np.where(iy,20.,1.);m.partial_fit(initial,iy,classes=[0,1],sample_weight=weights)
 cal,cy=make_stream(seed+2000,10000);cal=(cal-enc_mean)/enc_std;th=threshold(cy,m.predict_proba(cal)[:,1])
 version=0;versions=np.zeros(len(y),dtype=int);out=np.zeros(len(y));dec=np.zeros(len(y),dtype=int);det=[Detector(kind),Detector(kind)]
 updates=[];alarms=[];blocked=[];last=-9000;released=0;batch=300;lag=1800 # 60 seconds at 30/s
 for start in range(0,len(y),batch):
  end=min(start+batch,len(y));out[start:end]=m.predict_proba(x[start:end])[:,1];dec[start:end]=out[start:end]>=th;versions[start:end]=version
  upto=max(0,end-lag);alarm=False
  for i in range(released,upto):
   if versions[i]==version and det[y[i]].add(int(dec[i]!=y[i])):alarm=True;alarms.append({'event':i,'release_event':end,'time_seconds':end/30})
  released=upto
  tick=policy=='scheduled' and end%9000==0
  if policy=='frozen' or not (tick or alarm):continue
  if end-last<9000:blocked.append({'event':end,'reason':'cooldown'});continue
  lo=max(0,upto-50000);split=lo+int((upto-lo)*.8)
  if y[lo:split].sum()<64 or y[split:upto].sum()<32 or (upto-split-y[split:upto].sum())<2000:
   blocked.append({'event':end,'reason':'label_support'});continue
  import copy
  candidate=copy.deepcopy(m);t=time.perf_counter()
  candidate.partial_fit(x[lo:split],y[lo:split],sample_weight=np.where(y[lo:split],min(20.,(split-lo-y[lo:split].sum())/y[lo:split].sum()),1.))
  elapsed=time.perf_counter()-t;last=end
  a=candidate.predict_proba(x[split:upto])[:,1];b=m.predict_proba(x[split:upto])[:,1]
  gain=average_precision_score(y[split:upto],a)-average_precision_score(y[split:upto],b)
  promote=gain>=.005
  if promote:version+=1;m=candidate;th=threshold(y[split:upto],a);det=[Detector(kind),Detector(kind)]
  updates.append({'event':end,'seconds':elapsed,'gain':gain,'promoted':bool(promote)})
 cohort=slice(27000,81000)
 record={'seed':seed,'policy':policy,'detector':kind,'rows':len(y),'prevalence':float(y.mean()),'label_delay_seconds':60,'postchange_AP':average_precision_score(y[cohort],out[cohort]),'postchange_recall':float(dec[cohort][y[cohort]==1].mean()),'alarms':len(alarms),'prechange_alarms':sum(a['release_event']<27000 for a in alarms),'candidate_starts':len(updates),'promotions':sum(u['promoted'] for u in updates),'blocked_alarms':len(blocked)}
 future=[a['time_seconds']-900 for a in alarms if a['release_event']>=27000];record['first_alarm_delay_seconds']=min(future) if future else None
 save(f'results/stream_logs/{seed}_{policy}_{kind}.json',{'result':record,'updates':updates,'alarms':alarms,'blocked':blocked})
 return record
if __name__=='__main__':
 records=[]
 for seed in [42,43,44]:
  for policy,kind in [('frozen','window'),('frozen','ddm'),('frozen','ph'),('scheduled','window'),('triggered','window')]:
   z=run(seed,policy,kind);records.append(z);print(z,flush=True)
 pd.DataFrame(records).to_csv(ROOT/'results/stream_metrics.csv',index=False)
 save('results/stream_scope.json',{'implementation':'NumPy/scikit-learn in-process prototype','drift':'abrupt 60-degree equal-norm rotation at 900 s','rate':30,'rows':120000,'delay':60,'seeds':[42,43,44],'alarm_check':'window detector every 32 class observations, minimum 128 each side; differs from proposed per-label R3 check and class warmup','candidate_gate':'AP and FPR checks only; distributed shadow latency gate NOT implemented','limitations':['fixed untuned detector settings','three seeds only','no stable-only control','no gradual shift','no Kafka, Flink, Redis or Triton deployment','no class-correlation simulation','distributed shadow gate and rollback not implemented'],'interpretation':'pilot feasibility, not confirmation of H1-H3'})
