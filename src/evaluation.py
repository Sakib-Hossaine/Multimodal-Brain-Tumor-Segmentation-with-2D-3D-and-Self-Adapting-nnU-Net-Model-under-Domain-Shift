"""Strict held-out patient OOF inference and metric export."""
from pathlib import Path
import csv,json
import nibabel as nib,numpy as np,torch
from .dataset import rows_for
from .inference import _predict_patient
from .metrics import patient_metrics

def evaluate(root,model,checkpoint_dir=None):
 root=Path(root);splits=json.loads((root/'splits/all_folds.json').read_text(encoding='utf-8-sig'));rows=rows_for(root)
 default_dir='2d_unet_foreground_v2' if model=='2d' and (root/'models/2d_unet_foreground_v2').exists() else ('2d_unet' if model=='2d' else '3d_unet')
 model_dir=Path(checkpoint_dir) if checkpoint_dir else root/'models'/default_dir
 if not model_dir.is_absolute(): model_dir=root/model_dir
 tag=model_dir.name;out=root/'results/oof_predictions'/tag;out.mkdir(parents=True,exist_ok=True);records=[];seen=[]
 device='cuda' if torch.cuda.is_available() else 'cpu'
 if device!='cuda':raise RuntimeError('CUDA unavailable; refusing silent CPU inference')
 for fold in splits['folds']:
  ck=model_dir/f"fold_{fold['fold']}"/'best.pt'
  if not ck.exists():raise FileNotFoundError(f'Missing fold checkpoint: {ck}')
  st=torch.load(ck,map_location=device,weights_only=False)
  for pid in fold['validation_patient_ids']:
   prob=_predict_patient(st,model,rows[pid],device); ref_img=nib.load(rows[pid]['MASK']);ref=np.asanyarray(ref_img.dataobj)>0;pred=prob>=.5
   if pred.shape!=ref.shape:raise ValueError(f'OOF shape mismatch for {pid}: prediction {pred.shape}; reference {ref.shape}')
   met=patient_metrics(pred,ref,ref_img.header.get_zooms()[:3]);records.append({'model':model,'fold':fold['fold'],'patient_id':pid,**met});seen.append(pid)
   refmod=nib.load(rows[pid]['T1']);head=refmod.header.copy();nib.save(nib.Nifti1Image(prob.astype(np.float32),refmod.affine,head),out/f'{pid.replace(" ","_")}_prob.nii.gz');nib.save(nib.Nifti1Image(pred.astype(np.uint8),refmod.affine,head),out/f'{pid.replace(" ","_")}_mask.nii.gz')
 if len(seen)!=len(set(seen)) or set(seen)!=set(splits['patient_ids']):raise RuntimeError(f'OOF coverage failure: expected {len(splits["patient_ids"])} unique, got {len(set(seen))}')
 metricdir=root/'results/metrics';metricdir.mkdir(parents=True,exist_ok=True); stem=f'{model}_unet' if tag in ('2d_unet','3d_unet') else tag; path=metricdir/f'{stem}_metrics.csv'
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
 # fold-level aggregates are computed at patient level
 fs=[]
 for fold in splits['folds']:
  rr=[r for r in records if r['fold']==fold['fold']];fs.append({'model':model,'fold':fold['fold'],'n_patients':len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('dice','iou','precision','recall','specificity','accuracy','hd95_mm','assd_mm')}})
 with (metricdir/f'{stem}_fold_summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fs[0].keys());w.writeheader();w.writerows(fs)
 write_rollups(root)
 return records

def write_rollups(root):
 root=Path(root);md=root/'results/metrics'; allrows=[]
 for p in md.glob('*_metrics.csv'):
  if p.name in ('patient_level_metrics.csv',):continue
  allrows.extend(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
 if allrows:
  fields=list(allrows[0].keys())
  with (md/'patient_level_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(allrows)
 folds=[]
 for p in md.glob('*_fold_summary.csv'):folds.extend(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
 if folds:
  fields=list(folds[0].keys())
  with (md/'fold_summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(folds)
