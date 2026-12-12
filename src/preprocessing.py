"""MRI normalization, axis handling, and paired augmentation."""
import numpy as np
from scipy.ndimage import rotate, zoom, shift

def normalize_mri(volume):
    x=np.asarray(volume,dtype=np.float32); finite=np.isfinite(x); brain=finite&(x!=0)
    if not brain.any(): return np.zeros_like(x,dtype=np.float32)
    vals=x[brain]; lo,hi=np.percentile(vals,[0.5,99.5]); x=np.clip(x,lo,hi)
    mu=float(x[brain].mean()); sd=float(x[brain].std())
    out=np.zeros_like(x,dtype=np.float32)
    if sd>1e-6: out[brain]=(x[brain]-mu)/sd
    return out

def load_patient(paths):
    import nibabel as nib
    arrays=[]; ref=None
    for p in paths:
        im=nib.load(str(p)); a=np.asanyarray(im.dataobj).astype(np.float32)
        if ref is not None and (im.shape!=ref.shape or not np.allclose(im.affine,ref.affine,rtol=1e-5,atol=1e-4)):
            raise ValueError(f'Geometry mismatch: {p}')
        ref=im; arrays.append(a)
    image=np.stack([normalize_mri(a) for a in arrays[:3]],axis=0)
    mask=(arrays[3]>0).astype(np.float32)[None]
    # NIfTI XYZ -> model DYX; no voxel resampling or affine change.
    return image.transpose(0,3,2,1).copy(),mask.transpose(0,3,2,1).copy(),ref

def augment_pair(image,mask,rng,spatial=True,settings=None):
    settings=settings or {}
    flip_prob=float(settings.get("flip_probability",0.5)); rotate_prob=float(settings.get("rotation_probability",0.4)); scale_prob=float(settings.get("scale_probability",0.5)); rot=float(settings.get("rotation_degrees",7)); scale_range=settings.get("scale_range",[0.95,1.05]); noise_std=float(settings.get("noise_std",0.025)); shift=float(settings.get("intensity_shift",0.1)); intensity_scale=settings.get("intensity_scale",[0.9,1.1])
    if spatial:
        if settings.get("flip",True) and rng.random()<flip_prob: image=image[:,:,::-1,:].copy(); mask=mask[:,:,::-1,:].copy()
        if settings.get("flip",True) and rng.random()<flip_prob: image=image[:,:,:,::-1].copy(); mask=mask[:,:,:,::-1].copy()
        if rng.random()<rotate_prob:
            angle=float(rng.uniform(-rot,rot)); axes=(2,3)
            image=rotate(image,angle,axes=axes,reshape=False,order=1,mode='constant'); mask=rotate(mask,angle,axes=axes,reshape=False,order=0,mode='constant')
    if rng.random()<scale_prob:
        scale=float(rng.uniform(float(scale_range[0]),float(scale_range[1])))
        if image.ndim==4 and scale!=1:
            from scipy.ndimage import zoom as ndi_zoom
            def fit(a, order):
                z=ndi_zoom(a,(1,1,scale,scale) if a.ndim==4 else (1,scale,scale),order=order)
                target=a.shape[-2:]; out=np.zeros(a.shape,dtype=a.dtype)
                src=[]; dst=[]
                for old,new in zip(target,z.shape[-2:]):
                    n=min(old,new); src.append(slice((new-n)//2,(new+n)//2)); dst.append(slice((old-n)//2,(old+n)//2))
                if a.ndim==4: out[:,:,dst[0],dst[1]]=z[:,:,src[0],src[1]]
                else: out[:,dst[0],dst[1]]=z[:,src[0],src[1]]
                return out
            image=fit(image,1); mask=fit(mask,0)
    image=image.copy(); support=np.any(np.abs(image)>1e-6,axis=0)
    noise=rng.normal(0,noise_std,size=image.shape).astype(np.float32); image+=noise*support[None]
    image*=float(rng.uniform(float(intensity_scale[0]),float(intensity_scale[1]))); image+=float(rng.uniform(-shift,shift))*support[None]; image[:,~support]=0
    return image,mask
