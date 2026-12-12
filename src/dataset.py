from pathlib import Path
import csv, numpy as np, torch
from torch.utils.data import Dataset
from .preprocessing import load_patient,augment_pair

def rows_for(root):
    import json
    root=Path(root); rows=list(csv.DictReader((root/'results/data_validation_report.csv').open(encoding='utf-8-sig',newline='')))
    return {r['patient_id']:json.loads(r['paths']) for r in rows if r['valid'].lower()=='true'}
class SliceDataset(Dataset):
    def __init__(self,root,patient_ids,training=False,seed=42,augmentation=None,return_index=False):
        self.paths=rows_for(root); self.root=Path(root); self.ids=patient_ids; self.training=training; self.seed=seed; self.epoch=0; self.augmentation=augmentation or {}; self.cache={}; self.items=[]; self.return_index=return_index
        self.foreground_flags=[]
        for pid in patient_ids:
            _,m=self.patient(pid)
            self.items.extend((pid,z) for z in range(m.shape[1]))
            self.foreground_flags.extend(bool(m[0,z].any()) for z in range(m.shape[1]))
    def patient(self,pid):
        if pid not in self.cache:
            p=self.paths[pid]; self.cache[pid]=load_patient([p[k] for k in ('T1','T2','COR','MASK')])[:2]
        return self.cache[pid]
    def __len__(self): return len(self.items)
    def set_epoch(self,epoch): self.epoch=int(epoch)
    def __getitem__(self,i):
        pid,z=self.items[i]; x,m=self.patient(pid); x=x[:,z];m=m[:,z]
        if self.training:
            rng=np.random.default_rng(self.seed+self.epoch*len(self.items)+i); x,m=augment_pair(x[None],m[None],rng,settings=self.augmentation);x=x[0];m=m[0]
        sample=(torch.from_numpy(np.ascontiguousarray(x)),torch.from_numpy(np.ascontiguousarray(m)))
        return sample+(i,) if self.return_index else sample
class VolumeDataset(Dataset):
    def __init__(self,root,patient_ids): self.paths=rows_for(root); self.ids=patient_ids
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        pid=self.ids[i]; p=self.paths[pid]; x,m,ref=load_patient([p[k] for k in ('T1','T2','COR','MASK')]); return pid,torch.from_numpy(x),torch.from_numpy(m),ref
