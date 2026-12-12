import csv,json,pathlib
from itertools import combinations

def analyze(root='.'):
 from scipy.stats import wilcoxon
 root=pathlib.Path(root); base=root/'results/metrics'; files={'2d':'2d_unet_metrics.csv','3d':'3d_unet_metrics.csv','nnunet':'nnunet_metrics.csv'}; data={}
 for model,file in files.items():
  p=base/file;data[model]={}
  if p.exists():
   for r in csv.DictReader(p.open(encoding='utf-8-sig',newline='')):data[model][r['patient_id']]=r
 metrics=('dice','iou','precision','recall','specificity','hd95_mm','assd_mm'); summary=[]; tests=[]; import math
 for metric in metrics:
  for model in files:
   v=[float(r[metric]) for r in data[model].values() if r.get(metric) not in ('','inf','nan') and math.isfinite(float(r[metric]))]; nonfinite=[pid for pid,r in data[model].items() if r.get(metric) not in (None,'') and not math.isfinite(float(r[metric]))]
   if v:
    q=sorted(v); import numpy as np; rng=np.random.default_rng(42); boot=np.mean(rng.choice(v,size=(10000,len(v)),replace=True),axis=1); ci=np.percentile(boot,[2.5,97.5]); summary.append({'model':model,'metric':metric,'n':len(v),'n_nonfinite':len(nonfinite),'nonfinite_patient_ids':';'.join(nonfinite),'mean':sum(v)/len(v),'sd':__import__('statistics').stdev(v) if len(v)>1 else 0,'mean_ci95_low':float(ci[0]),'mean_ci95_high':float(ci[1]),'median':__import__('statistics').median(v),'q1':float(np.percentile(v,25)),'q3':float(np.percentile(v,75))})
   else:summary.append({'model':model,'metric':metric,'n':0,'n_nonfinite':len(data[model]),'nonfinite_patient_ids':';'.join(data[model]),'mean':'','sd':'','mean_ci95_low':'','mean_ci95_high':'','median':'','q1':'','q3':''})
  for a,b in combinations(files,2):
   common=sorted(set(data[a])&set(data[b])); x=[float(data[a][i][metric]) for i in common]; y=[float(data[b][i][metric]) for i in common]
   n_nonfinite_pairs=sum(not (math.isfinite(u) and math.isfinite(v)) for u,v in zip(x,y));ok=[i for i,(u,v) in enumerate(zip(x,y)) if math.isfinite(u) and math.isfinite(v)];x=[x[i] for i in ok];y=[y[i] for i in ok]
   try: stat,p=wilcoxon(x,y,zero_method='wilcox') if len(x)>0 else (None,None)
   except ValueError:stat,p=None,None
   d=[u-v for u,v in zip(x,y)]; sd=__import__('statistics').stdev(d) if len(d)>1 else 0
   if d:
    import numpy as np
    rng=np.random.default_rng(42); boot=np.mean(rng.choice(d,size=(10000,len(d)),replace=True),axis=1); ci_low,ci_high=np.percentile(boot,[2.5,97.5])
   else: ci_low=ci_high=None
   tests.append({'metric':metric,'model_a':a,'model_b':b,'paired_n':len(x),'nonfinite_pairs':n_nonfinite_pairs,'missing_a':';'.join(sorted(set(data[b])-set(data[a]))),'missing_b':';'.join(sorted(set(data[a])-set(data[b]))),'wilcoxon_stat':stat,'p_raw':p,'paired_mean_difference':float(np.mean(d)) if d else None,'difference_ci95_low':float(ci_low) if ci_low is not None else None,'difference_ci95_high':float(ci_high) if ci_high is not None else None,'paired_effect_dz':(sum(d)/len(d)/sd if sd else None) if d else None})
 # Holm correction within each metric's pairwise family.
 for metric in metrics:
  ix=[i for i,r in enumerate(tests) if r['metric']==metric and r['p_raw'] is not None]
  if ix:
   ordered=sorted(ix,key=lambda i:tests[i]['p_raw']); m=len(ordered); running=0.0
   for rank,i in enumerate(ordered):
    value=min(1.0,(m-rank)*tests[i]['p_raw']); running=max(running,value); tests[i]['p_holm']=running
 valid_ids=json.loads((root/'splits/all_folds.json').read_text(encoding='utf-8-sig'))['patient_ids']; missing_rows=[]
 for m in files:
  absent=sorted(set(valid_ids)-set(data[m]));missing_rows.append({'model':m,'n_expected':len(valid_ids),'n_predictions':len(data[m]),'missing_count':len(absent),'missing_patient_ids':';'.join(absent)})
 with (base/'oof_missing_predictions.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=missing_rows[0].keys());w.writeheader();w.writerows(missing_rows)
 fold_data={}
 for r in csv.DictReader((base/'fold_summary.csv').open(encoding='utf-8-sig')) if (base/'fold_summary.csv').exists() else []:
  fold_data.setdefault((r['model'],r['fold']),r)
 fold_roll=[]
 for m in files:
  rr=[v for (model,_),v in fold_data.items() if model.startswith(m)]
  for metric in metrics:
   vals=[float(r[metric]) for r in rr if metric in r and r[metric] not in ('inf','')]
   fold_roll.append({'model':m,'metric':metric,'n_folds':len(vals),'mean_fold_mean':sum(vals)/len(vals) if vals else '', 'sd_across_fold_means':__import__('statistics').stdev(vals) if len(vals)>1 else 0 if vals else ''})
 with (base/'fold_level_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fold_roll[0].keys());w.writeheader();w.writerows(fold_roll)
 for name,rows in [('final_model_comparison.csv',summary),('paired_statistical_tests.csv',tests)]:
  if rows:
   with (base/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 return summary,tests
