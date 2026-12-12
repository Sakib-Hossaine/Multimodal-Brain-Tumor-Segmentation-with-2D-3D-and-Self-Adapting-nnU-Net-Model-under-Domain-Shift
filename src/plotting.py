"""Publication-oriented plots generated only from recorded training and OOF data."""
from pathlib import Path
import csv,json
import matplotlib.pyplot as plt
import numpy as np

def plot_all(root='.'):
 root=Path(root);out=root/'results/figures';out.mkdir(parents=True,exist_ok=True)
 # Curves per fold: loss, patient Dice, IoU, learning rate
 for folder in (root/'models').glob('*_unet*/fold_*'):
  hp=folder/'history.json'
  if not hp.exists():continue
  h=json.loads(hp.read_text(encoding='utf-8-sig'));ep=[x['epoch']+1 for x in h]
  for key,title in [('train_loss','Training loss'),('val_loss','Validation loss'),('train_accuracy_sampled','Sampled training accuracy'),('val_accuracy','Validation patient accuracy'),('train_dice','Training slice/patch Dice'),('val_dice','Validation patient Dice'),('train_iou','Training IoU'),('val_iou','Validation patient IoU'),('lr','Learning rate')]:
   v=[x.get(key) for x in h]
   if not any(x is not None for x in v):continue
   scale=100 if 'accuracy' in key else 1; fig,ax=plt.subplots(figsize=(6,4));ax.plot(ep,[None if x is None else x*scale for x in v],lw=2);ax.set(xlabel='Epoch',ylabel=title+(' (%)' if scale==100 else ''),title=f'{folder.parent.name} {folder.name}');ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/f'{folder.parent.name}_{folder.name}_{key}.png',dpi=240);plt.close(fig)
  for a,b,title in [('train_loss','val_loss','Loss'),('train_dice','val_dice','Dice'),('train_iou','val_iou','IoU'),('train_accuracy_sampled','val_accuracy','Accuracy (%)')]:
   fig,ax=plt.subplots(figsize=(6,4));scale=100 if 'Accuracy' in title else 1;ax.plot(ep,[None if x.get(a) is None else x.get(a)*scale for x in h],label='Sampled training' if 'Accuracy' in title else 'Training');ax.plot(ep,[None if x.get(b) is None else x.get(b)*scale for x in h],label='Validation');ax.set(xlabel='Epoch',ylabel=title,title=f'{folder.parent.name} {folder.name}: {title}');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/f'{folder.parent.name}_{folder.name}_{title.split()[0].lower()}_train_validation.png',dpi=240);plt.close(fig)
 # Patient-level OOF and fold comparisons
 metric_files=sorted(p for p in (root/'results/metrics').glob('*_metrics.csv') if p.name!='patient_level_metrics.csv'); models={}
 for f in metric_files:
  rows=list(csv.DictReader(f.open(encoding='utf-8-sig')));models[f.stem.replace('_metrics','')]=rows
 # nnU-Net does not record epoch-wise accuracy. Plot the available patient-level
 # OOF validation accuracy by fold, with across-patient SD and explicit context.
 nn_rows=models.get('nnunet',[])
 fold_ids=sorted({int(r['fold']) for r in nn_rows if r.get('fold','').isdigit()})
 if fold_ids and all(r.get('accuracy') not in ('','inf','-inf','nan',None) for r in nn_rows):
  means=[];sds=[];counts=[]
  for fold_id in fold_ids:
   vals=np.asarray([float(r['accuracy'])*100 for r in nn_rows if int(r['fold'])==fold_id])
   means.append(float(vals.mean()));sds.append(float(vals.std(ddof=1)) if len(vals)>1 else 0.0);counts.append(len(vals))
  fig,ax=plt.subplots(figsize=(7,4.5));x=np.arange(len(fold_ids))
  ax.bar(x,means,yerr=sds,capsize=5,color='#4778a8',edgecolor='black',alpha=.9)
  ax.set_xticks(x,[f'Fold {f}\n(n={n})' for f,n in zip(fold_ids,counts)])
  ax.set_ylim(0,100);ax.set_ylabel('Patient-level voxel accuracy (%)')
  ax.set_xlabel('Held-out validation fold');ax.set_title('nnU-Net OOF validation accuracy by fold (mean ± SD)')
  for xi,mean in zip(x,means):ax.text(xi,mean+.12,f'{mean:.2f}%',ha='center',va='bottom',fontsize=9)
  ax.grid(axis='y',alpha=.25);fig.tight_layout(rect=(0,.07,1,1))
  fig.text(.5,.015,'Background voxels dominate accuracy; interpret alongside Dice, sensitivity and specificity.',ha='center',fontsize=8)
  fig.savefig(out/'nnunet_validation_accuracy_by_fold.png',dpi=240);plt.close(fig)
 for metric in ('dice','iou','precision','recall','specificity','accuracy','hd95_mm','assd_mm'):
  fig,ax=plt.subplots(figsize=(7,4)); data=[];labels=[]
  for name,rows in models.items():
   vals=[float(r[metric]) for r in rows if r.get(metric) not in ('','inf','nan')]
   if vals:data.append(vals);labels.append(name)
  if data:
   ax.boxplot(data,labels=labels,showmeans=True);ax.set_ylabel(metric);ax.set_title(f'Patient-level OOF {metric}');ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(out/f'patient_oof_{metric}_boxplot.png',dpi=240)
  plt.close(fig)
 # Explicit fold mean and SD bars
 f=root/'results/metrics/fold_summary.csv'
 if f.exists():
  rows=list(csv.DictReader(f.open(encoding='utf-8-sig')));
  for metric in ('dice','hd95_mm','accuracy'):
   fig,ax=plt.subplots(figsize=(8,4));names=sorted(set(r['model'] for r in rows));width=.8/max(1,len(names))
   for j,name in enumerate(names):
    rr=[r for r in rows if r['model']==name];ax.bar(np.arange(len(rr))+j*width,[float(r[metric]) for r in rr],width,label=name)
   ax.set_xticks(np.arange(5)+width*(len(names)-1)/2,[f'Fold {i}' for i in range(1,6)]);ax.set_ylabel(metric);ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/f'foldwise_{metric}.png',dpi=240);plt.close(fig)
 # Patient-level distributions by model, with paired patient rows in CSV sources
 for metric in ('dice','hd95_mm','accuracy'):
  fig,ax=plt.subplots(figsize=(8,4));
  for name,rows in models.items():
   vals=[float(r[metric]) for r in rows if r.get(metric) not in ('','inf','nan')];
   if vals:ax.hist(vals,bins=15,alpha=.35,label=name)
  ax.set(xlabel=metric,ylabel='Patients',title=f'Patient-level {metric} distribution');ax.legend();fig.tight_layout();fig.savefig(out/f'patient_distribution_{metric}.png',dpi=240);plt.close(fig)
 # Mean and SD model comparison for Dice and HD95
 for metric in ('dice','hd95_mm','accuracy'):
  names=[];means=[];sds=[]
  for name,rows in models.items():
   v=[float(r[metric]) for r in rows if r.get(metric) not in ('','inf','nan')]
   if v:names.append(name);means.append(float(np.mean(v)));sds.append(float(np.std(v,ddof=1)) if len(v)>1 else 0)
  if names:
   fig,ax=plt.subplots(figsize=(7,4));ax.bar(names,means,yerr=sds,capsize=4);ax.set_ylabel(metric);ax.set_title(f'Mean ± SD patient OOF {metric}');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/f'model_mean_sd_{metric}.png',dpi=240);plt.close(fig)
 plot_confusion_matrices(root,out)
 plot_metric_correlations(models,out)
 plot_overlays(root,out)

def plot_metric_correlations(models,out):
 """Per-model Pearson correlations among patient-level OOF metrics."""
 cols=('dice','iou','precision','recall','specificity','accuracy','hd95_mm','assd_mm')
 labels=('Dice','IoU','Precision','Recall','Specificity','Accuracy','HD95','ASSD')
 for model,rows in models.items():
  present=[c for c in cols if rows and all(c in r for r in rows)]
  if len(present)<2:continue
  mat=np.array([[float(r[c]) if r[c] not in ('','inf','-inf','nan') else np.nan for c in present] for r in rows],dtype=float)
  # Keep only metrics with at least two finite observations and nonzero variance.
  keep=[j for j in range(mat.shape[1]) if np.isfinite(mat[:,j]).sum()>=2 and np.nanstd(mat[:,j])>0]
  if len(keep)<2:continue
  mat=mat[:,keep]; names=[labels[cols.index(present[j])] for j in keep]
  corr=np.ma.corrcoef(np.ma.masked_invalid(mat),rowvar=False).filled(np.nan)
  fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1);ax.set_xticks(range(len(names)),labels=names,rotation=45,ha='right');ax.set_yticks(range(len(names)),labels=names);ax.set_title(f'{model}: patient-level OOF metric correlation');
  for i in range(len(names)):
   for j in range(len(names)):
    if np.isfinite(corr[i,j]):ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=8)
  fig.colorbar(im,ax=ax,label='Pearson r');fig.tight_layout();fig.savefig(out/f'{model}_metric_correlation_heatmap.png',dpi=240);plt.close(fig)

def plot_confusion_matrices(root,out):
 """Plot voxel-pooled OOF confusion matrices, with exact counts and row rates."""
 root=Path(root);metrics_dir=root/'results/metrics';summary=[]
 for path in sorted(p for p in metrics_dir.glob('*_metrics.csv') if p.name!='patient_level_metrics.csv'):
  stem=path.stem.removesuffix('_metrics')
  rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
  if not rows or not all(k in rows[0] for k in ('tn','fp','fn','tp')):continue
  tn=sum(int(r['tn']) for r in rows);fp=sum(int(r['fp']) for r in rows);fn=sum(int(r['fn']) for r in rows);tp=sum(int(r['tp']) for r in rows)
  mat=np.array([[tn,fp],[fn,tp]],dtype=np.int64);den=mat.sum(axis=1,keepdims=True);rates=np.divide(mat,den,out=np.zeros_like(mat,dtype=float),where=den>0)
  for actual,rowname in enumerate(('background','tumor')):
   for predicted,colname in enumerate(('background','tumor')):summary.append({'model':stem,'actual':rowname,'predicted':colname,'voxel_count':int(mat[actual,predicted]),'row_normalized_rate':float(rates[actual,predicted])})
  fig,ax=plt.subplots(figsize=(5.8,4.8));im=ax.imshow(rates,cmap='Blues',vmin=0,vmax=1);ax.set_xticks([0,1],labels=['Background','Tumor']);ax.set_yticks([0,1],labels=['Background','Tumor']);ax.set_xlabel('Predicted label');ax.set_ylabel('Reference label');ax.set_title(f'{stem} OOF confusion matrix (all voxels)')
  for i in range(2):
   for j in range(2):ax.text(j,i,f'{mat[i,j]:,}\n{rates[i,j]:.1%}',ha='center',va='center',color='white' if rates[i,j]>.55 else 'black',fontsize=11)
  fig.colorbar(im,ax=ax,label='Row-normalized fraction');fig.tight_layout();fig.savefig(out/f'{stem}_oof_confusion_matrix.png',dpi=240);plt.close(fig)
 if summary:
  with (metrics_dir/'oof_confusion_matrices.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

def plot_overlays(root,out):
 import nibabel as nib
 from .dataset import rows_for
 from .preprocessing import normalize_mri
 rows=rows_for(root)
 pred_root=Path(root)/'results/oof_predictions'
 for folder in sorted(p for p in pred_root.iterdir() if p.is_dir()) if pred_root.exists() else []:
  model=folder.name
  candidates=[]
  for maskpath in sorted(folder.rglob('*_mask.nii.gz')):
   pid=maskpath.name[:-len('_mask.nii.gz')].replace('_',' ')
   if pid not in rows:continue
   gt_img=nib.load(rows[pid]['MASK']);gt=np.asanyarray(gt_img.dataobj)>0
   pred_img=nib.load(str(maskpath));pred=np.asanyarray(pred_img.dataobj)>0
   if pred.shape!=gt.shape or not np.allclose(pred_img.affine,gt_img.affine,rtol=1e-5,atol=1e-4):
    raise ValueError(f'Overlay geometry mismatch for {pid}: {maskpath}')
   tp=np.count_nonzero(pred & gt);fp=np.count_nonzero(pred & ~gt);fn=np.count_nonzero(~pred & gt)
   denom=2*tp+fp+fn;score=1.0 if denom==0 else 2*tp/denom
   candidates.append((float(score),pid,maskpath,gt))
  if len(candidates)<7:continue
  candidates.sort(key=lambda item:(item[0],item[1]))
  # Keep the first three cases already shared with the user, then add four
  # distinct cases sampled across the remaining patient-level Dice ranking.
  previously_shown={
   '2d_unet_foreground_v2': {'Patient 11','Patient 18','Patient 1'},
   '3d_unet': {'Patient 11','Patient 1','Patient 22'},
   'nnunet': {'Patient 11','Patient 1','Patient 25'},
  }.get(model, set())
  remaining=[item for item in candidates if item[1] not in previously_shown]
  if len(remaining)<4:continue
  extra_indices=np.linspace(0,len(remaining)-1,4,dtype=int)
  already_saved=set()
  for saved in Path(out).glob(f'{model}_*_overlay.png'):
   patient_name=saved.stem[len(model)+1:-len('_overlay')].replace('_',' ')
   already_saved.add(patient_name)
  selected_ids=previously_shown|already_saved|{remaining[i][1] for i in extra_indices}
  chosen=[item for item in candidates if item[1] in selected_ids]
  for score,pid,maskpath,gt in chosen:
   p=rows[pid]
   # Work in canonical RAS axes so slice labels always match anatomy. Keep the
   # native voxels; account for thick through-plane spacing in display aspect.
   t1_img=nib.as_closest_canonical(nib.load(p['T1']))
   gt_img=nib.as_closest_canonical(nib.load(p['MASK']))
   pred_img=nib.as_closest_canonical(nib.load(str(maskpath)))
   t1=np.asarray(t1_img.dataobj,dtype=np.float32)
   gt=np.asanyarray(gt_img.dataobj)>0
   pr=np.asanyarray(pred_img.dataobj)>0
   spacing=np.linalg.norm(t1_img.affine[:3,:3],axis=0)
   z=int(np.where(gt)[2].mean()) if gt.any() else t1.shape[2]//2;y=int(np.where(gt)[1].mean()) if gt.any() else t1.shape[1]//2;x=int(np.where(gt)[0].mean()) if gt.any() else t1.shape[0]//2
   views=[(normalize_mri(t1[:,:,z]),gt[:,:,z],pr[:,:,z],'Axial',spacing[1]/spacing[0]),(normalize_mri(t1[:,y,:]),gt[:,y,:],pr[:,y,:],'Coronal',spacing[2]/spacing[0]),(normalize_mri(t1[x,:,:]),gt[x,:,:],pr[x,:,:],'Sagittal',spacing[2]/spacing[1])]
   fig,axs=plt.subplots(3,2,figsize=(9,12))
   for i,(base,g,r,title,aspect) in enumerate(views):
    base=np.rot90(base);g=np.rot90(g);r=np.rot90(r);axs[i,0].imshow(base,cmap='gray',aspect=aspect);axs[i,0].imshow(np.ma.masked_where(~g,g),cmap='Reds',alpha=.65,vmin=0,vmax=1,aspect=aspect);axs[i,0].imshow(np.ma.masked_where(~r,r),cmap='Blues',alpha=.6,vmin=0,vmax=1,aspect=aspect);axs[i,0].set_title(title+' overlay (GT red, prediction blue)');axs[i,1].imshow(np.rot90(g.astype(int)),cmap='Reds',vmin=0,vmax=1,aspect=aspect);axs[i,1].imshow(np.ma.masked_where(~np.rot90(r),np.rot90(r)),cmap='Blues',alpha=.8,vmin=0,vmax=1,aspect=aspect);axs[i,1].set_title(title+' ground truth / prediction')
    for ax in axs[i]:ax.axis('off')
   fig.suptitle(f'{model}: {pid} (Dice={score:.3f})');fig.tight_layout();fig.savefig(out/f'{model}_{pid.replace(" ","_")}_overlay.png',dpi=220);plt.close(fig)
