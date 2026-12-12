from pathlib import Path
import argparse,json,random,time,csv,platform
import numpy as np, torch, yaml
from torch.utils.data import DataLoader,WeightedRandomSampler
from .dataset import SliceDataset,VolumeDataset
from .models.unet2d import UNet2D
from .models.unet3d import UNet3D
from .models.timm_unet2d import TimmUNet2D
from .losses import BCEDiceLoss
from .metrics import patient_metrics
from .preprocessing import load_patient,augment_pair

def seed_all(seed): random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def sliding_predict(model,x,patch,overlap=.5,amp=True):
    # x [C,D,H,W], tile with weighted overlap accumulation.
    c,d,h,w=x.shape; pd,ph,pw=patch; stride=[max(1,int(v*(1-overlap))) for v in patch]; starts=[]
    for n,p,s in zip((d,h,w),patch,stride): starts.append(list(range(0,max(n-p,0)+1,s))+([max(0,n-p)] if n>p else [0]))
    out=torch.zeros((1,d,h,w),device=x.device); weight=torch.zeros_like(out)
    for z in starts[0]:
     for y in starts[1]:
      for xx in starts[2]:
       sl=(slice(z,min(z+pd,d)),slice(y,min(y+ph,h)),slice(xx,min(xx+pw,w))); chunk=x[:,sl[0],sl[1],sl[2]]
       pad=(0,pw-chunk.shape[3],0,ph-chunk.shape[2],0,pd-chunk.shape[1]); chunk=torch.nn.functional.pad(chunk,pad)
       with torch.autocast('cuda',enabled=amp): pred=model(chunk[None])[0]
       pred=torch.sigmoid(pred).float()[:,:sl[0].stop-sl[0].start,:sl[1].stop-sl[1].start,:sl[2].stop-sl[2].start]
       out[:,sl[0],sl[1],sl[2]]+=pred;weight[:,sl[0],sl[1],sl[2]]+=1
    return (out/weight.clamp_min(1)).squeeze(0)

def run_fold(model_name,fold,root='.',resume=False,backbone=None,epochs=None,seed=None,tag=None,hard_mining=None,cosine_warmup=None):
    root=Path(root); cfg=yaml.safe_load((root/'configs/config.yaml').read_text(encoding='utf-8-sig')); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if cfg.get('gpu',{}).get('require_cuda',True) and device.type!='cuda': raise RuntimeError('CUDA unavailable; refusing silent CPU training')
    cfg.setdefault('experiment',{})
    if backbone is not None:
        cfg['experiment']['backbone']=backbone; cfg['experiment']['pretrained']=backbone!='scratch'
        if backbone!='scratch': cfg['early_stopping_patience']=cfg['experiment'].get('patience',15)
    if epochs is not None: cfg['max_epochs']=int(epochs)
    if seed is not None: cfg['seed']=int(seed)
    if tag is not None: cfg['experiment']['run_tag']=str(tag)
    elif backbone is not None: cfg['experiment']['run_tag']=f"{backbone}_seed{cfg['seed']}"
    elif model_name=='2d' and not cfg['experiment'].get('run_tag'):
        cfg['experiment']['run_tag']='foreground_v2'
    if hard_mining is not None: cfg['experiment']['hard_example_mining']=bool(hard_mining)
    if cosine_warmup is not None: cfg['experiment']['cosine_warmup']=bool(cosine_warmup)
    if device.type!='cuda': raise RuntimeError('This pipeline currently requires a CUDA device')
    free_bytes,total_bytes=torch.cuda.mem_get_info(); print(torch.cuda.get_device_name(0),round(free_bytes/1024**3,2),'GiB free /',round(total_bytes/1024**3,2),'GiB total')
    if model_name=='3d' and cfg.get('gpu',{}).get('auto_patch_size',True) and free_bytes < 12*1024**3: cfg['3d']['patch_size']=[16,96,96]
    if model_name=='3d' and cfg.get('gpu',{}).get('auto_patch_size',True) and free_bytes < 8*1024**3: cfg['3d']['patch_size']=[16,64,64]
    if model_name=='2d' and cfg.get('gpu',{}).get('auto_batch_size',True) and free_bytes < 8*1024**3: cfg['2d']['batch_size']=max(1,cfg['2d']['batch_size']//2)
    splits=json.loads((root/'splits/all_folds.json').read_text(encoding='utf-8')); fs=splits['folds'] if fold=='all' else [splits['folds'][int(fold)-1]]
    for f in fs:
        try: _train_one(root,cfg,model_name,f,device,resume)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise RuntimeError(f'CUDA out of memory on {model_name} fold {f["fold"]}. Last completed epoch remains resumable; lower batch/patch settings in configs/config.yaml.') from e

def _train_one(root,cfg,name,fold,device,resume):
    seed_all(cfg['seed']+fold['fold']); tr,va=fold['training_patient_ids'],fold['validation_patient_ids']; base_dir='2d_unet' if name=='2d' else '3d_unet'; tag=cfg.get('experiment',{}).get('run_tag','');out=root/'models'/(base_dir+('_'+tag if tag else ''))/f"fold_{fold['fold']}";out.mkdir(parents=True,exist_ok=True); run_start=time.time(); (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    if name=='2d':
      hard=bool(cfg.get('experiment',{}).get('hard_example_mining',False)); train_ds=SliceDataset(root,tr,True,cfg['seed']+fold['fold'],cfg.get('augmentation'),return_index=hard); val_ds=SliceDataset(root,va,False)
      exp=cfg.get('experiment',{}); backbone=exp.get('backbone','scratch')
      model=(TimmUNet2D(backbone,pretrained=exp.get('pretrained',True)) if backbone!='scratch' else UNet2D(base_channels=cfg['2d']['base_channels'],norm=cfg['2d'].get('norm','group'))).to(device)
      bs=cfg['2d']['batch_size']; fg_weight=float(cfg.get('loss',{}).get('foreground_slice_weight',3.0)); base_weights=torch.tensor([fg_weight if flag else 1.0 for flag in train_ds.foreground_flags],dtype=torch.double); sampler=WeightedRandomSampler(base_weights.clone(),len(train_ds),replacement=True,generator=torch.Generator()); train_loader=DataLoader(train_ds,batch_size=bs,shuffle=False,sampler=sampler,num_workers=cfg['workers'],pin_memory=True,persistent_workers=cfg['workers']>0); val_loader=DataLoader(val_ds,batch_size=1,num_workers=cfg['workers'],pin_memory=True)
    else:
      model=UNet3D(base_channels=cfg['3d']['base_channels']).to(device); train_ds=VolumeDataset(root,tr); val_ds=VolumeDataset(root,va);bs=1;train_loader=None;val_loader=None
    exp=cfg.get('experiment',{}); backbone=exp.get('backbone','scratch')
    if name=='2d' and backbone!='scratch':
      enc_lr=float(exp.get('encoder_learning_rate',1e-4)); dec_lr=float(exp.get('decoder_learning_rate',cfg['learning_rate']))
      opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':enc_lr},{'params':[p for n,p in model.named_parameters() if not n.startswith('encoder.')],'lr':dec_lr}],weight_decay=cfg['weight_decay'])
    else: opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    warmup=int(exp.get('warmup_epochs',0)); total=int(cfg['max_epochs'])
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e: (e+1)/max(1,warmup) if e<warmup else .5*(1+np.cos(np.pi*min(1,(e-warmup)/max(1,total-warmup))))) if exp.get('cosine_warmup',False) else torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=5,factor=.5)
    crit=BCEDiceLoss(cfg['loss']['bce_weight'],cfg['loss']['dice_weight'],cfg['loss'].get('smooth',1.0),cfg['loss'].get('pos_weight')); scaler=torch.amp.GradScaler('cuda',enabled=cfg.get('gpu',{}).get('amp',True)); start=0;best=-1;bad=0;hist=[]; ck=out/'last.pt'
    if resume and ck.exists():
      z=torch.load(ck,map_location=device,weights_only=False);model.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);sched.load_state_dict(z['scheduler']);scaler.load_state_dict(z['scaler']);start=z['epoch']+1;best=z['best_dice'];bad=z['bad_epochs'];hist=z.get('history',[])
      if 'rng_python' in z: random.setstate(z['rng_python']);np.random.set_state(z['rng_numpy']);torch.set_rng_state(z['rng_torch'].cpu());torch.cuda.set_rng_state_all(z['rng_cuda'])
      if hard and 'hard_weights' in z: sampler.weights=z['hard_weights'].clone()
    for epoch in range(start,cfg['max_epochs']):
      model.train(); tl=[]; train_dice=[]; train_iou=[]; train_correct=0;train_pixels=0;hard_scores=[]
      if name=='2d': train_ds.set_epoch(epoch)
      if name=='2d': sampler.generator.manual_seed(cfg['seed']+fold['fold']+epoch)
      if name=='2d':
       for batch in train_loader:
        x,y=batch[:2]
        x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
        valid=torch.any(x.abs()>1e-6,dim=1,keepdim=True)
        with torch.autocast('cuda',enabled=cfg.get('gpu',{}).get('amp',True)): logits=model(x); loss=crit(logits,y,valid)
        pr=(torch.sigmoid(logits.detach())>=.5)&valid; yy=y>=.5; train_correct+=(pr==yy).sum().item();train_pixels+=yy.numel();inter=(pr&yy).flatten(1).sum(1).float(); denom=pr.flatten(1).sum(1)+yy.flatten(1).sum(1); sd=torch.where(denom==0,torch.ones_like(denom),2*inter/denom).cpu(); train_dice.extend(sd.tolist()); union=(pr|yy).flatten(1).sum(1); train_iou.append(float(torch.where(union==0,torch.ones_like(inter),inter/union.clamp_min(1)).mean()))
        if hard: hard_scores.extend(zip(batch[2].tolist(),sd.tolist()))
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();tl.append(loss.item())
      else:
       # Sample a configurable patch batch for every training patient. 70% of
       # centers come from tumor voxels; the rest are uniform background candidates.
       for case_i,(pid,x,y,ref) in enumerate(train_ds):
        x,y=augment_pair(x.numpy(),y.numpy(),np.random.default_rng(cfg['seed']+epoch*1009+case_i),True,cfg.get('augmentation'))
        x=torch.from_numpy(x).to(device);y=torch.from_numpy(y).to(device)
        patch=cfg['3d']['patch_size'];patch_x=[];patch_y=[];fg=torch.nonzero(y[0]>0.5)
        for _ in range(int(cfg['3d'].get('batch_size',1))):
         if len(fg) and random.random()<.7: center=fg[torch.randint(len(fg),(1,)).item()]
         else: center=torch.tensor([random.randrange(y.shape[1]),random.randrange(y.shape[2]),random.randrange(y.shape[3])])
         starts=[max(0,min(int(center[i])-patch[i]//2,y.shape[i+1]-patch[i])) for i in range(3)]
         sl=tuple(slice(a,a+b) for a,b in zip(starts,patch));patch_x.append(x[(slice(None),)+sl]);patch_y.append(y[(slice(None),)+sl])
        xx=torch.stack(patch_x);yy=torch.stack(patch_y);opt.zero_grad(set_to_none=True)
        valid=torch.any(xx.abs()>1e-6,dim=1,keepdim=True)
        with torch.autocast('cuda',enabled=cfg.get('gpu',{}).get('amp',True)): logits=model(xx); loss=crit(logits,yy,valid)
        pr=(torch.sigmoid(logits.detach())>=.5)&valid; yyb=yy>=.5;train_correct+=(pr==yyb).sum().item();train_pixels+=yyb.numel();inter=(pr&yyb).sum().item(); train_dice.append(2*inter/max(1,(pr.sum()+yyb.sum()).item())); train_iou.append(inter/max(1,(pr|yyb).sum().item()))
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();tl.append(loss.item())
      model.eval(); metrics=[];vl=[]
      with torch.no_grad():
       if name=='2d':
        sums={pid:[] for pid in va}
        for (pid,z), (x,y) in zip(val_ds.items,val_loader):
         if x.ndim!=4 or y.ndim!=4: raise RuntimeError(f'2D validation batch must be [B,C,H,W], got image={tuple(x.shape)} mask={tuple(y.shape)}')
         x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
         with torch.autocast('cuda',enabled=cfg.get('gpu',{}).get('amp',True)): logits=model(x)
         valid=torch.any(x.abs()>1e-6,dim=1,keepdim=True);vl.append(crit(logits,y,valid).item());sums[pid].append((z,(torch.sigmoid(logits[0,0])*valid[0,0]).cpu().numpy()))
        for pid,items in sums.items():
         pth=val_ds.paths[pid]; ref=val_ds.patient(pid)[1][0].transpose(2,1,0); prob=np.zeros_like(ref)
         for z,a in items:prob[:,:,z]=a.T
         metrics.append(patient_metrics(prob>=.5,ref>=.5,nib_spacing(pth['T1'])))
       else:
        for pid,x,y,ref in val_ds:
         valid=torch.any(x.abs()>1e-6,dim=0).numpy(); prob=sliding_predict(model,x.to(device),cfg['3d']['patch_size'],cfg['3d'].get('overlap',.5),cfg.get('gpu',{}).get('amp',True)).cpu().numpy()*valid; target=y[0].numpy(); metrics.append(patient_metrics(prob>=.5,y[0].numpy()>=.5,nib_spacing(val_ds.paths[pid]['T1'],True))); pp=np.clip(prob,1e-6,1-1e-6); soft_target=target*valid; bce=float((-(soft_target*np.log(pp)+(1-soft_target)*np.log(1-pp))*valid).sum()/max(1,valid.sum())); soft_dice=(2*float((pp*soft_target).sum())+cfg['loss'].get('smooth',1.0))/(float((pp*valid).sum()+soft_target.sum())+cfg['loss'].get('smooth',1.0)); vl.append(cfg['loss']['bce_weight']*bce+cfg['loss']['dice_weight']*(1-soft_dice))
      if name=='2d' and hard and hard_scores:
       sums=np.zeros(len(train_ds),np.float64);counts=np.zeros(len(train_ds),np.int64)
       for i,score in hard_scores: sums[i]+=score;counts[i]+=1
       seen=counts>0; mean_score=np.divide(sums,counts,out=np.zeros_like(sums),where=seen); hardness=np.ones(len(train_ds),np.float64); hardness[seen]=np.clip(1+2*(1-mean_score[seen]),1,3); sampler.weights=base_weights*torch.as_tensor(hardness,dtype=torch.double)
      dice=float(np.mean([m['dice'] for m in metrics]));sched.step() if exp.get('cosine_warmup',False) else sched.step(dice);row={'epoch':epoch,'train_loss':float(np.mean(tl)),'train_accuracy_sampled':train_correct/max(1,train_pixels),'train_dice':float(np.mean(train_dice)) if train_dice else None,'train_iou':float(np.mean(train_iou)) if train_iou else None,'val_accuracy':float(np.mean([m['accuracy'] for m in metrics])),'val_iou':float(np.mean([m['iou'] for m in metrics])),'val_loss':float(np.mean(vl)) if vl else None,'val_dice':dice,'lr':opt.param_groups[0]['lr']};hist.append(row)
      state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best_dice':max(best,dice),'bad_epochs':bad,'seed':cfg['seed']+fold['fold'],'fold':fold['fold'],'configuration':cfg,'history':hist,'hard_weights':sampler.weights.clone() if name=='2d' and hard else None,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
      if dice>best:best=dice;bad=0;state['best_dice']=best;state['bad_epochs']=bad;torch.save(state,out/'best.pt')
      else:bad+=1
      state['bad_epochs']=bad;torch.save(state,ck)
      (out/'history.json').write_text(json.dumps(hist,indent=2)); line=f"{name} fold {fold['fold']} epoch {epoch+1} val_dice {dice:.4f} val_accuracy {row['val_accuracy']:.4f} train_loss {row['train_loss']:.4f}\n"; print(line.strip()); (out/'train.log').open('a',encoding='utf-8').write(line)
      if bad>=cfg['early_stopping_patience']:break
    (out/'run_metadata.json').write_text(json.dumps({'best_epoch':max(hist,key=lambda x:x['val_dice'])['epoch'] if hist else None,'best_validation_dice':best,'seconds':time.time()-run_start,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'gpu_memory_total_gib':torch.cuda.get_device_properties(0).total_memory/1024**3,'gpu_memory_free_at_finish_gib':torch.cuda.mem_get_info()[0]/1024**3,'configuration':cfg,'seed':cfg['seed']+fold['fold'],'versions':{k:__import__('importlib.metadata',fromlist=['version']).version(k) for k in ('nibabel','numpy','scipy','scikit-learn','PyYAML')}},indent=2))

def nib_spacing(p, model_axis=False):
    import nibabel as nib
    z=tuple(float(x) for x in nib.load(str(p)).header.get_zooms()[:3])
    return z[::-1] if model_axis else z
