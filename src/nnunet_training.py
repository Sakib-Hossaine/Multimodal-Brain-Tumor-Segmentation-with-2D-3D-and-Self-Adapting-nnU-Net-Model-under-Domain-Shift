"""Launch official nnU-Net v2 folds using the project's saved patient splits."""
from pathlib import Path
import os
import shutil
import subprocess


def train_nnunet(root='.', fold='all', configuration='3d_fullres', epochs=150, resume=False):
    root=Path(root).resolve()
    raw=root/'nnUNet_raw'
    preprocessed=root/'nnUNet_preprocessed'
    results=root/'models'/'nnunet'
    dataset=preprocessed/'Dataset501_BrainTumor'
    required=(raw/'Dataset501_BrainTumor'/'dataset.json',
              dataset/'nnUNetPlans.json',dataset/'splits_final.json')
    missing=[str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError('nnU-Net preparation/saved folds missing: '+', '.join(missing))
    executable=shutil.which('nnUNetv2_train')
    if not executable:
        raise RuntimeError('nnUNetv2_train not found. Activate the project .venv and install nnunetv2.')
    if fold=='all':
        fold_numbers=list(range(5))
    else:
        user_fold=int(fold)
        if user_fold not in range(1,6):
            raise ValueError('nnU-Net fold must be 1-5 or all')
        fold_numbers=[user_fold-1]
    env=os.environ.copy()
    env['nnUNet_raw']=str(raw)
    env['nnUNet_preprocessed']=str(preprocessed)
    env['nnUNet_results']=str(results)
    ext_trainers=root/'src'/'nnunet_ext_trainers'
    env['nnUNet_extTrainer']=str(ext_trainers)
    env['NNUNET_CUSTOM_EPOCHS']=str(int(epochs))
    env['nnUNet_n_proc_DA']='2'
    results.mkdir(parents=True,exist_ok=True)
    print(f"nnU-Net data-augmentation workers per GPU: {env['nnUNet_n_proc_DA']}",flush=True)
    for nnunet_fold in fold_numbers:
        trainer='nnUNetTrainer_CustomEpochs'
        cmd=[executable,'501',configuration,str(nnunet_fold),'-tr',trainer,'-device','cuda']
        if resume:
            fold_dirs=list(results.glob(f"*/{trainer}__nnUNetPlans__{configuration}/fold_{nnunet_fold}"))
            has_checkpoint=bool(fold_dirs and (list(fold_dirs[0].glob('checkpoint_latest.*')) or
                                                list(fold_dirs[0].glob('checkpoint_final.*'))))
            if has_checkpoint: cmd.append('--c')
        print('Running official nnU-Net:', ' '.join(cmd),flush=True)
        subprocess.run(cmd,cwd=root,env=env,check=True)
