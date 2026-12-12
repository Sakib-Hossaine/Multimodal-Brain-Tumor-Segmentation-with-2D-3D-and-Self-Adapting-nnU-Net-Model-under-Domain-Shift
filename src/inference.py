"""Complete-volume custom-model inference with affine-preserving NIfTI output."""
import argparse
from pathlib import Path
import nibabel as nib,numpy as np,torch
from .preprocessing import normalize_mri
from .models.unet2d import UNet2D
from .models.unet3d import UNet3D
from .models.timm_unet2d import TimmUNet2D

def _predict_patient(st,model,paths,device,tta=False):
 ims=[nib.load(paths[k]) for k in ('T1','T2','COR')];base=ims[0]
 for im in ims[1:]:
  if im.shape!=base.shape or not np.allclose(im.affine,base.affine,rtol=1e-5,atol=1e-4):raise ValueError('Modality geometry mismatch during inference')
 cfg=st['configuration']; backbone=cfg.get('experiment',{}).get('backbone','scratch'); net=((TimmUNet2D(backbone,pretrained=False) if backbone!='scratch' else UNet2D(base_channels=cfg['2d']['base_channels'],norm=cfg['2d'].get('norm','group'))) if model=='2d' else UNet3D(base_channels=cfg['3d']['base_channels'])).to(device);net.load_state_dict(st['model']);net.eval()
 x=np.stack([normalize_mri(np.asanyarray(im.dataobj)) for im in ims])
 # NIfTI arrays are [C,X,Y,Z]. 2D batches need [Z,C,Y,X]; 3D needs [C,Z,Y,X].
 model_input=x.transpose(3,0,2,1) if model=='2d' else x.transpose(0,3,2,1)
 xt=torch.from_numpy(model_input.copy()).to(device)
 with torch.no_grad():
  if model=='2d':
   ps=[]
   for z in range(xt.shape[0]):
    sl=xt[z:z+1]; accum=torch.zeros(sl.shape[-2:],device=device); n=0
    for scale in ((.75,1.,1.25) if tta else (1.,)):
     size=(max(32,round(sl.shape[-2]*scale)),max(32,round(sl.shape[-1]*scale)))
     inp=torch.nn.functional.interpolate(sl,size=size,mode='bilinear',align_corners=False) if size!=sl.shape[-2:] else sl
     with torch.autocast('cuda',enabled=cfg.get('gpu',{}).get('amp',True)):
      p=torch.sigmoid(net(inp)).float()
      pf=torch.sigmoid(net(torch.flip(inp,(-1,)))).float().flip(-1)
     p=(p+pf)/2
     p=torch.nn.functional.interpolate(p,size=sl.shape[-2:],mode='bilinear',align_corners=False)[0,0] if p.shape[-2:]!=sl.shape[-2:] else p[0,0]
     accum+=p; n+=1
    ps.append((accum/n).cpu().numpy())
   prob=np.stack(ps).transpose(2,1,0)
  else:
   from .training import sliding_predict
   prob=sliding_predict(net,xt,cfg['3d']['patch_size'],cfg['3d'].get('overlap',.5),cfg.get('gpu',{}).get('amp',True)).cpu().numpy().transpose(2,1,0)
 if prob.shape!=base.shape:raise ValueError(f'Prediction axes incorrect: {prob.shape} != {base.shape}')
 support=np.any(np.abs(x)>1e-6,axis=0)
 return prob*support.astype(np.float32)

def infer(root,model,fold,patient_ids=None,probability=False,input_dir=None,tta=False,checkpoint_dir=None,output_dir=None):
 from .dataset import rows_for
 root=Path(root);rows=rows_for(root);device='cuda' if torch.cuda.is_available() else 'cpu'
 if device!='cuda':raise RuntimeError('CUDA unavailable; refusing silent CPU inference')
 model_dir=Path(checkpoint_dir) if checkpoint_dir else root/'models'/('2d_unet' if model=='2d' else '3d_unet')
 if not model_dir.is_absolute(): model_dir=root/model_dir
 out=Path(output_dir) if output_dir else root/'results/predictions'/('2d_unet' if model=='2d' else '3d_unet')
 if not out.is_absolute(): out=root/out
 out.mkdir(parents=True,exist_ok=True)
 st=torch.load(model_dir/f'fold_{fold}'/'best.pt',map_location=device,weights_only=False)
 if input_dir:
  d=Path(input_dir);work=[(d.name,{'T1':str(d/'T1.nii.gz'),'T2':str(d/'T2_final.nii.gz'),'COR':str(d/'COR_final.nii.gz')})]
 else: work=[(pid,rows[pid]) for pid in (patient_ids or list(rows))]
 for pid,paths in work:
  prob=_predict_patient(st,model,paths,device,tta=tta);ref=nib.load(paths['T1'])
  data=prob.astype(np.float32) if probability else (prob>=.5).astype(np.uint8)
  suffix='prob' if probability else 'mask'
  nib.save(nib.Nifti1Image(data,ref.affine,ref.header),out/f'{pid.replace(" ","_")}_{suffix}.nii.gz')
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['2d','3d'],required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--patient',action='append');ap.add_argument('--probability',action='store_true');ap.add_argument('--input-dir');ap.add_argument('--tta',action='store_true');ap.add_argument('--checkpoint-dir');ap.add_argument('--output-dir');a=ap.parse_args();infer('.',a.model,a.fold,a.patient,a.probability,a.input_dir,a.tta,a.checkpoint_dir,a.output_dir)
if __name__=='__main__':main()
