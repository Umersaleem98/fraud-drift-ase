"""Fetch public repository provenance; implementations are not silently claimed as deployed."""
import json,urllib.request
from pathlib import Path
repos=['namebrandon/Sparkov_Data_Generation','apache/kafka','apache/flink','redis/redis','triton-inference-server/server']
out=Path(__file__).resolve().parent/'sources';out.mkdir(exist_ok=True)
records=[]
for repo in repos:
 req=urllib.request.Request('https://api.github.com/repos/'+repo,headers={'User-Agent':'SE860-reproducibility'})
 with urllib.request.urlopen(req,timeout=45) as r:meta=json.load(r)
 req=urllib.request.Request('https://api.github.com/repos/'+repo+'/commits?per_page=1',headers={'User-Agent':'SE860-reproducibility'})
 with urllib.request.urlopen(req,timeout=45) as r:commits=json.load(r)
 rec={'repository':repo,'url':meta['html_url'],'default_branch':meta['default_branch'],'commit':commits[0]['sha'],'license':meta.get('license'),'usage':'generator provenance only' if repo.startswith('namebrandon') else 'proposed infrastructure; NOT deployed in this benchmark'}
 records.append(rec)
 req=urllib.request.Request('https://raw.githubusercontent.com/'+repo+'/'+meta['default_branch']+'/README.md',headers={'User-Agent':'SE860-reproducibility'})
 try:
  with urllib.request.urlopen(req,timeout=45) as r:(out/(repo.replace('/','_')+'_README.md')).write_bytes(r.read())
 except Exception as e:rec['readme_note']=str(e)
 print(repo,rec['commit'],flush=True)
(out/'repository_manifest.json').write_text(json.dumps(records,indent=2))
