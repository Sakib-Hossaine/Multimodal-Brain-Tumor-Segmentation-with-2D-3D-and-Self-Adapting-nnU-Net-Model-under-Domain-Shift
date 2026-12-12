import csv, json, pathlib, argparse
import numpy as np
from sklearn.model_selection import KFold

def make_folds(root='.', seed=42, n_splits=5, reuse=True):
    root=pathlib.Path(root); report=root/'results'/'data_validation_report.csv'; splitdir=root/'splits'; splitdir.mkdir(parents=True,exist_ok=True)
    if not report.exists(): raise FileNotFoundError('Run python train.py --validate first')
    rows=list(csv.DictReader(report.open(encoding='utf-8',newline=''))); valid=[r for r in rows if r['valid'].lower()=='true']
    if len(valid)<n_splits: raise ValueError(f'Need at least {n_splits} validated patients, found {len(valid)}')
    allpath=splitdir/'all_folds.json'
    if reuse and allpath.exists():
        obj=json.loads(allpath.read_text(encoding='utf-8'))
        if obj.get('patient_ids')==[r['patient_id'] for r in valid] and obj.get('seed')==seed and obj.get('n_splits')==n_splits:
            verify(obj['folds'],[r['patient_id'] for r in valid]); return obj['folds']
        raise ValueError('Saved folds exist but patient set/config differs. Archive them explicitly before regenerating.')
    ids=[r['patient_id'] for r in valid]; volumes=np.array([int(r['tumor_voxels']) for r in valid])
    splitter=KFold(n_splits=n_splits,shuffle=True,random_state=seed)
    folds=[]
    for j,(train_idx,val_idx) in enumerate(splitter.split(ids)):
        va=sorted(ids[i] for i in val_idx); tr=sorted(ids[i] for i in train_idx)
        fold={'fold':j+1,'training_patient_ids':tr,'validation_patient_ids':va,'random_seed':seed,'validation_tumor_voxels':{ids[i]:int(volumes[i]) for i in val_idx},'leakage_verified':not bool(set(tr)&set(va))}
        folds.append(fold); (splitdir/f'fold_{j+1}.json').write_text(json.dumps(fold,indent=2)+'\n',encoding='utf-8')
    verify(folds,ids)
    (splitdir/'all_folds.json').write_text(json.dumps({'n_splits':n_splits,'seed':seed,'shuffle':True,'patient_ids':ids,'folds':folds},indent=2)+'\n',encoding='utf-8')
    with (splitdir/'cross_validation_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['fold','n_train','n_validation','training_patient_ids','validation_patient_ids','validation_tumor_voxels','leakage_verified'])
        for x in folds:w.writerow([x['fold'],len(x['training_patient_ids']),len(x['validation_patient_ids']),';'.join(x['training_patient_ids']),';'.join(x['validation_patient_ids']),json.dumps(x['validation_tumor_voxels']),x['leakage_verified']])
    return folds

def verify(folds, ids):
    held=[]
    for f in folds:
        tr=set(f['training_patient_ids']); va=set(f['validation_patient_ids'])
        if tr&va: raise ValueError(f"Leakage in fold {f['fold']}")
        if tr|va!=set(ids): raise ValueError(f"Patient coverage mismatch fold {f['fold']}")
        held.extend(va)
    if len(held)!=len(set(held)) or set(held)!=set(ids): raise ValueError('Each patient must be validation exactly once')
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--regenerate',action='store_true'); a=ap.parse_args()
    fs=make_folds(a.root,a.seed,a.folds,reuse=not a.regenerate)
    for f in fs: print(f"Fold {f['fold']}: train={len(f['training_patient_ids'])}, val={len(f['validation_patient_ids'])}: {', '.join(f['validation_patient_ids'])}")
