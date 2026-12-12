$ErrorActionPreference = 'Stop'
if (Test-Path .\.venv\Scripts\Activate.ps1) { . .\.venv\Scripts\Activate.ps1 }
python train.py --validate
python train.py --make-folds
python prepare_nnunet.py --export
$env:nnUNet_raw = (Resolve-Path .\nnUNet_raw).Path
$env:nnUNet_preprocessed = (Resolve-Path .\nnUNet_preprocessed).Path
New-Item -ItemType Directory -Force .\models\nnunet | Out-Null
$env:nnUNet_results = (Resolve-Path .\models\nnunet).Path
# Official planning and preprocessing (GPU training still does not start here).
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
python -m src.nnunet_inspect
python -m src.nnunet_splits
# Start training explicitly when compute time is authorized:
# python train.py --model 2d --fold all
# python train.py --model 3d --fold all
# 1..5 | ForEach-Object { nnUNetv2_train 501 3d_fullres ($_ - 1) -tr nnUNetTrainer -device cuda }
