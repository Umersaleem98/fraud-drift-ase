"""Produce an evidence-populated LaTeX manuscript from logged measurements."""
from pathlib import Path
import re,json,hashlib
import pandas as pd
from docx import Document
from run import ROOT,save
paper=ROOT/'paper';src=paper/'paper_template.tex'
data=json.loads((ROOT/'results/test_metrics.json').read_text());by={x['family']:x for x in data};l=by['logistic'];g=by['hist_gradient_boosting']
manifest=json.loads((ROOT/'results/split_manifest.json').read_text());pilot=pd.read_csv(ROOT/'results/stream_metrics.csv')
stats=pilot.groupby(['policy','detector']).agg({'postchange_AP':['mean','std'],'candidate_starts':'mean','promotions':'mean','first_alarm_delay_seconds':'mean','prechange_alarms':'mean'})
frozen=stats.loc[('frozen','window')];scheduled=stats.loc[('scheduled','window')];triggered=stats.loc[('triggered','window')]
def f(x):return f'{float(x):.4f}'
vals={'NALL':f"{manifest['rows']:,}",'LRAP':f(l['average_precision']),'GBAP':f(g['average_precision']),'LRVAL':f(l['validation_ap']),'GBVAL':f(g['validation_ap']),'LRNAME':l['name'].replace('_',r'\_'),'GBNAME':g['name'].replace('_',r'\_'),'FAP':f(frozen[('postchange_AP','mean')]),'SAP':f(scheduled[('postchange_AP','mean')]),'TAP':f(triggered[('postchange_AP','mean')]),'SPROM':f'{scheduled[("promotions","mean")]:.2f}'}
for tag,kind in [('WDELAY','window'),('DDELAY','ddm'),('PDELAY','ph')]:
 vals[tag]=f'{stats.loc[("frozen",kind)][("first_alarm_delay_seconds","mean")]:.1f}'
vals['DALARMS']=f'{stats.loc[("frozen","ddm")][("prechange_alarms","mean")]:.2f}'
ci=json.loads((ROOT/'results/validation_checks.json').read_text())['intervals']
for k,col in [('CILR','logistic_AP'),('CIGB','hist_AP'),('CIDIF','AP_difference_hist_minus_logistic')]:
 vals[k]=f"[{ci[col][0]:.4f}, {ci[col][1]:.4f}]"
vals['SPLITS']='\n'.join(f"{n.title()} & {a['rows']:,} & {a['positives']:,} & {100*a['prevalence']:.3f} \\\\" for n,a in manifest['partitions'].items())
rows=[]
for label,key,multi,fmt in [('AP','average_precision',1,'.4f'),('ROC-AUC','roc_auc',1,'.4f'),('Precision','precision',1,'.4f'),('Recall','recall',1,'.4f'),('F1','f1',1,'.4f'),('FPR (\\%)','fpr',100,'.3f'),('Fit seconds, selected candidate','fit_seconds',1,'.2f'),('Model-only p99 (ms)','model_only_p99_ms',1,'.3f')]:
 rows.append(f'{label} & {format(l[key]*multi,fmt)} & {format(g[key]*multi,fmt)} \\\\')
vals['RESULTROWS']='\n'.join(rows)
vals['STREAMROWS']='\n'.join(f'{label} & {s[("postchange_AP","mean")]:.4f} $\\pm$ {s[("postchange_AP","std")]:.4f} & {s[("candidate_starts","mean")]:.1f} & {s[("promotions","mean")]:.2f} \\\\' for label,s in [('Frozen',frozen),('Scheduled',scheduled),('Triggered',triggered)])
winner='Histogram gradient boosting' if g['average_precision']>l['average_precision'] else 'Logistic regression'
vals['OFFLINEINTERPRETATION']=winner+' yields the higher AP on this split. The result is consistent with a nonlinear boundary in the supplied amount, category and temporal features, but it does not identify which feature caused the gain. Balanced class weighting did not automatically improve the logistic model: all six validation trials are retained so this choice is inspectable. A large AP improvement on simulated data is evidence about this benchmark, not a real-bank effectiveness claim.'

def tex(t):
 t=t.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('≥',r'$\ge$').replace('–','--').replace('\ufffd','--').replace('\xa0',' ')
 return re.sub(r'\[(\d+)\]',lambda m:r'\cite{r'+m[1]+'}',t)
table=json.loads((paper/'literature_matrix.json').read_text(encoding='utf8'))
vals['MATRIX']='\n'.join(' & '.join(tex(c) for c in row)+r'\\' for row in table)
s=src.read_text()
for k,v in vals.items():s=s.replace('@@'+k+'@@',v)
assert '@@' not in s
s=s.replace('one sequential pass, batch 256, learning rate','one sequential pass, learning rate')
s=s.replace('The prototype uses \\texttt{partial\\_fit} on the buffer; its estimator implementation controls internal iteration.','The prototype uses one \\texttt{partial\\_fit} call on the fitting buffer; it does not implement a separate 256-event minibatch loop.')
(paper/'583675_Umer_Saleem_Training_Results.tex').write_text(s,encoding='utf8')
refs=(paper/'reference_extract.txt').read_text(encoding='utf8').splitlines()
rf=r'\begin{thebibliography}{20}'+'\n'
for i,t in enumerate(refs,1):
 t=re.sub(r'^\[\d+\]\s*','',t).replace('\ufffd','--').replace('�','--')
 if i==11:t=t.replace('Li et al.','J. Li et al.')
 rf+=r'\bibitem{r'+str(i)+'} '+tex(t)+'\n'
rf+=r'\end{thebibliography}'+'\n'
(paper/'references.tex').write_text(rf,encoding='utf8')
save('results/code_manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')})
# Editable narrative version: headings, measured tables and source map. Formulas remain in LaTeX source.
d=Document();sec=d.sections[0]
from docx.shared import Inches,Pt,RGBColor
sec.top_margin=sec.bottom_margin=Inches(.65)
for name in ['Normal','Heading 1','Heading 2','Title']:
 d.styles[name].font.name='Calibri';d.styles[name].font.color.rgb=RGBColor(0,0,0)
d.styles['Normal'].font.size=Pt(11)
d.add_paragraph('Empirical Baselines for Latency-Bound Drift Adaptation in Financial Streams','Title')
d.add_paragraph('Umer Saleem | CMS 583675 | SE-860 Advanced Software Engineering')
d.add_heading('Measured results overview',1)
d.add_paragraph(f"Original Sparkov rows: {manifest['rows']:,}. The final test contains {manifest['partitions']['test']['rows']:,} transactions and {manifest['partitions']['test']['positives']:,} frauds. Test AP is {l['average_precision']:.4f} for logistic regression and {g['average_precision']:.4f} for histogram gradient boosting. Hyperparameters and thresholds were selected on earlier validation events.")
t=d.add_table(rows=1,cols=3);t.style='Light Shading Accent 1'
for c,txt in zip(t.rows[0].cells,['Metric','Logistic','Histogram boosting']):c.text=txt
for key in ['average_precision','roc_auc','precision','recall','f1','fpr','fit_seconds','model_only_p99_ms']:
 for c,txt in zip(t.add_row().cells,[key,f'{l[key]:.5f}',f'{g[key]:.5f}']):c.text=txt
d.add_heading('How to reproduce the measurements',1)
d.add_paragraph('Open PowerShell in model_training. Run RUN_ALL.ps1 after creating the environment described in README.md. The full dataset is downloaded from the original Kaggle endpoint. No Kaggle API token is stored in the code.')
for command in ['py -3.12 -m venv .venv',r'.\\.venv\\Scripts\\python.exe -m pip install -r requirements-lock.txt',r'.\\.venv\\Scripts\\python.exe test_invariants.py',r'.\\.venv\\Scripts\\python.exe run.py download',r'.\\.venv\\Scripts\\python.exe run.py train',r'.\\.venv\\Scripts\\python.exe stream_experiment.py']:
 d.add_paragraph(command)
d.add_heading('Validation and interpretation',1)
d.add_paragraph('Training and validation are earlier than the final test. Scaling and category vocabularies are fitted on training only. Model tuning uses validation AP; the final test does not choose hyperparameters. The threshold maximizes validation recall at no more than 1% validation FPR. Its actual test FPR must still be reported.')
d.add_paragraph('Model-only p99 excludes feature preparation, queues and network calls. It does not validate the proposed 50 ms service target. The controlled drift results are pilot evidence with three seeds and fixed detector settings; they do not establish a universal winning update policy.')
d.add_heading('Controlled stream pilot',1)
d.add_paragraph(f'Mean post-change AP: frozen {vals["FAP"]}, scheduled {vals["SAP"]}, triggered {vals["TAP"]}. The triggered policy uses fewer candidate starts; the scheduled policy has higher AP in this pilot.')
d.add_heading('Where to find each value',1)
for text in ['results/test_metrics.json: final AP, ROC-AUC, precision, recall, F1, FPR, confusion counts and model-only timings.', 'results/tuning.csv: every validation trial and candidate fit time.', 'results/split_manifest.json: partition sizes, positive counts, dates and prevalence.', 'results/stream_metrics.csv: all seed, detector and policy outcomes.', 'results/stream_logs/: candidate gains, promotions, alarms and blocked update reasons.', 'models/: fitted estimator, encoder, feature order and frozen threshold.', 'paper/: extended manuscript and its LaTeX source.']:
 d.add_paragraph(text)
d.add_heading('Precision recall curves',1);d.add_picture(str(ROOT/'results/precision_recall.png'),width=Inches(6))
d.add_heading('Reference list',1)
for t in refs:d.add_paragraph(t.replace('\ufffd','-'))
d.add_heading('Resource availability',1)
d.add_paragraph('Original source dataset: https://www.kaggle.com/datasets/kartik2112/fraud-detection')
for repo in json.loads((ROOT/'sources/repository_manifest.json').read_text()):
 d.add_paragraph(repo['url']+' — '+repo['usage']+'; inspected commit '+repo['commit'])
d.save(paper/'583675_Umer_Saleem_Training_Guide.docx')
print('Populated LaTeX and Word from measured JSON/CSV.')
