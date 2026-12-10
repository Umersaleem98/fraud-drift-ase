"""Verify saved metrics and compute exploratory paired card-bootstrap AP intervals."""
import json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from run import ROOT,save,metrics
records=json.loads((ROOT/'results/test_metrics.json').read_text())
frames={r['family']:pd.read_csv(ROOT/'results'/f"{r['family']}_predictions.csv") for r in records}
for r in records:
 d=frames[r['family']];got=metrics(d.y,d.score,r['threshold'])
 assert all(abs(got[k]-r[k])<1e-10 for k in ['average_precision','roc_auc','precision','recall','f1','fpr'])
a=frames['logistic'];b=frames['hist_gradient_boosting']
assert a.id.equals(b.id) and a.y.equals(b.y)
cards=pd.read_csv(ROOT/'data/raw/fraudTest.csv',usecols=['trans_num','cc_num'],dtype=str).rename(columns={'trans_num':'id'})
joined=a[['id','y']].merge(cards,on='id',validate='one_to_one')
assert joined.id.equals(a.id)
code,ids=pd.factorize(joined.cc_num);rng=np.random.default_rng(2026);results=[]
for i in range(100):
 counts=np.bincount(rng.integers(0,len(ids),size=len(ids)),minlength=len(ids));weights=counts[code]
 la=average_precision_score(a.y,a.score,sample_weight=weights);gb=average_precision_score(b.y,b.score,sample_weight=weights)
 results.append((la,gb,gb-la))
v=np.asarray(results);ci={k:list(map(float,np.percentile(v[:,i],[2.5,97.5]))) for i,k in enumerate(['logistic_AP','hist_AP','AP_difference_hist_minus_logistic'])}
save('results/validation_checks.json',{'saved_metrics_recomputed':True,'paired_test_ids_match':True,'bootstrap':'100 paired card-level resamples, exploratory percentile intervals; temporal dependence across cards not addressed','seed':2026,'intervals':ci})
print(ci)
