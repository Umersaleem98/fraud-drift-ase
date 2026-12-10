"""Export the exact generated pilot datasets for inspection and reuse."""
import numpy as np,hashlib
from stream_experiment import make_stream
from run import ROOT,save
out=ROOT/'data/controlled';out.mkdir(parents=True,exist_ok=True)
meta=[]
for seed in [42,43,44]:
 x,y=make_stream(seed);p=out/f'rotation_seed{seed}.npz'
 np.savez_compressed(p,X=x,y=y,event_seconds=np.arange(len(y))/30,label_release_seconds=(np.arange(len(y))+1800)/30)
 meta.append({'seed':seed,'path':str(p.relative_to(ROOT)),'rows':len(y),'positives':int(y.sum()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'shift_seconds':900,'constant_label_delay_seconds':60})
save('data/controlled/manifest.json',meta)
print('Exported controlled traces for all three pilot seeds.')
