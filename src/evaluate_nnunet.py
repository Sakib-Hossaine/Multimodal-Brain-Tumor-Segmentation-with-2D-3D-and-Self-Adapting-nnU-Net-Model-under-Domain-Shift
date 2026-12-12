"""Run official nnU-Net v2 fold inference and compute patient-level OOF metrics."""
from pathlib import Path
import csv,json,os,shutil,subprocess,sys
import nibabel as nib,numpy as np
from .metrics import patient_metrics

def evaluate_nnunet(root='.',configuration='3d_fullres'):
 root=Path(root).resolve();raw=root/'nnUNet_raw/Dataset501_BrainTumor';prep=root/'nnUNet_preprocessed/Dataset501_BrainTumor';labels=raw/'labelsTr';plans=prep/'nnUNetPlans.json';oof=root/'results/oof_predictions/nnunet';oof.mkdir(parents=True,exist_ok=True);official_pred=root/'results/nnunet_oof_evaluation';official_pred.mkdir(parents=True,exist_ok=True)
 for x in (raw,prep,labels):
  if not x.exists():raise FileNotFoundError(f'Missing nnU-Net directory: {x}')
 if not plans.exists():raise FileNotFoundError(f'Run official planning first: {plans}')
 ds=json.loads((raw/'dataset.json').read_text(encoding='utf-8-sig')); mapping=json.loads((raw/'patient_map.json').read_text(encoding='utf-8-sig'));case_to_pid={case:pid for case,pid in mapping.items()};splits=json.loads((root/'splits/all_folds.json').read_text(encoding='utf-8-sig'));env=os.environ.copy();env['nnUNet_raw']=str(root/'nnUNet_raw');env['nnUNet_preprocessed']=str(root/'nnUNet_preprocessed');env['nnUNet_results']=str(root/'models/nnunet');env['nnUNet_extTrainer']=str(root/'src'/'nnunet_ext_trainers');env['NNUNET_CUSTOM_EPOCHS']='150';pred_by_case={}
 for f in splits['folds']:
  inp=root/'results/nnunet_inference'/f'fold_{f["fold"]}'/'images';out=root/'results/nnunet_inference'/f'fold_{f["fold"]}'/'predictions';inp.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
  for pid in f['validation_patient_ids']:
   case=next(k for k,v in case_to_pid.items() if v==pid)
   for ch in range(3):shutil.copy2(raw/'imagesTr'/f'{case}_{ch:04d}.nii.gz',inp/f'{case}_{ch:04d}.nii.gz')
  predict_cli=Path(sys.executable).parent/('nnUNetv2_predict.exe' if os.name=='nt' else 'nnUNetv2_predict')
  cmd=[str(predict_cli) if predict_cli.exists() else 'nnUNetv2_predict','-i',str(inp),'-o',str(out),'-d','501','-c',configuration,'-f',str(f['fold']-1),'-tr','nnUNetTrainer_CustomEpochs','-device','cuda','--disable_tta']
  subprocess.run(cmd,env=env,check=True)
  for pid in f['validation_patient_ids']:
   case=next(k for k,v in case_to_pid.items() if v==pid);src=out/f'{case}.nii.gz'
   if not src.exists():raise FileNotFoundError(f'nnU-Net did not predict held-out patient {pid}: {src}')
   pred_by_case[case]=src
 records=[];seen=[]
 for case,src in pred_by_case.items():
  pid=case_to_pid[case];p=nib.load(str(src));gt=nib.load(str(labels/f'{case}.nii.gz'));pr=np.asanyarray(p.dataobj)>0;ref=np.asanyarray(gt.dataobj)>0
  if pr.shape!=ref.shape or not np.allclose(p.affine,gt.affine,rtol=1e-5,atol=1e-4):raise ValueError(f'nnU-Net output geometry mismatch for {pid}')
  metrics=patient_metrics(pr,ref,gt.header.get_zooms()[:3]);records.append({'model':'nnunet','fold':next(f['fold'] for f in splits['folds'] if pid in f['validation_patient_ids']),'patient_id':pid,**metrics});seen.append(pid)
  shutil.copy2(src,oof/f'{pid.replace(" ","_")}_mask.nii.gz');shutil.copy2(src,official_pred/f'{case}.nii.gz')
  pred_dir=root/'results/predictions/nnunet';pred_dir.mkdir(parents=True,exist_ok=True);shutil.copy2(src,pred_dir/f'{pid.replace(" ","_")}_mask.nii.gz')
 if len(seen)!=len(set(seen)) or set(seen)!=set(splits['patient_ids']):raise RuntimeError('nnU-Net OOF coverage is incomplete or contains duplicate patients')
 expected={f'{case}.nii.gz' for case in case_to_pid}
 actual={p.name for p in official_pred.glob('*.nii.gz')}
 if actual!=expected:raise RuntimeError(f'Official nnU-Net OOF evaluation folder mismatch; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
 with (root/'results/metrics/nnunet_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
 fold_rows=[]
 for fold in splits['folds']:
  rr=[r for r in records if r['fold']==fold['fold']];fold_rows.append({'model':'nnunet','fold':fold['fold'],'n_patients':len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('dice','iou','precision','recall','specificity','accuracy','hd95_mm','assd_mm')}})
 with (root/'results/metrics/nnunet_fold_summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fold_rows[0].keys());w.writeheader();w.writerows(fold_rows)
 from .evaluation import write_rollups
 write_rollups(root)
 # Official nnU-Net evaluation utility over the complete OOF prediction set.
 official=root/'results/metrics/nnunet_official_evaluation.json'
 eval_cli=Path(sys.executable).parent/('nnUNetv2_evaluate_folder.exe' if os.name=='nt' else 'nnUNetv2_evaluate_folder')
 subprocess.run([str(eval_cli) if eval_cli.exists() else 'nnUNetv2_evaluate_folder',str(labels),str(official_pred),'-djfile',str(raw/'dataset.json'),'-pfile',str(plans),'-o',str(official)],env=env,check=True)
 return records
