"""Generate matching nnU-Net splits_final.json from the already saved folds."""
import json,pathlib

def write_nnunet_splits(root='.'):
 root=pathlib.Path(root);ds=root/'nnUNet_preprocessed/Dataset501_BrainTumor';ds.mkdir(parents=True,exist_ok=True);allf=json.loads((root/'splits/all_folds.json').read_text(encoding='utf-8-sig'));mapping=json.loads((root/'nnUNet_raw/Dataset501_BrainTumor/patient_map.json').read_text(encoding='utf-8-sig'));pid_case={v:k for k,v in mapping.items()};folds=[]
 for f in allf['folds']:
  tr=[pid_case[p] for p in f['training_patient_ids']];va=[pid_case[p] for p in f['validation_patient_ids']]
  if set(tr)&set(va) or set(tr)|set(va)!=set(pid_case.values()):raise ValueError(f'Invalid nnU-Net fold {f["fold"]}')
  folds.append({'train':tr,'val':va})
 path=ds/'splits_final.json';path.write_text(json.dumps(folds,indent=2)+chr(10),encoding='utf-8');return path
if __name__=='__main__':print(write_nnunet_splits())
