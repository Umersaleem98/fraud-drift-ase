from run import features,threshold
import pandas as pd
import numpy as np
# Same-time events must not see each other.
a=pd.DataFrame({'timestamp':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-01 00:01:00'],format='mixed'),'trans_num':['a','b','c'],'cc_num':['1']*3,'amt':[10.,20.,30.],'category':['x']*3})
df,x=features(a)
assert list(x.count_5m)==[0,0,2]
b=a.copy();b.loc[2,'amt']=9999
assert np.allclose(features(b)[1].iloc[:2].select_dtypes('number'),x.iloc[:2].select_dtypes('number'))
t=threshold(np.array([0]*100+[1]*3),np.arange(103)/103)
assert np.isfinite(t) and 0<=t<=1
print('Causal-history, timestamp-tie and threshold tests passed.')
