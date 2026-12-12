# Brain tumor segmentation thesis pipeline

This project uses validated existing NIfTI data under `data/` and `masks/`. It never creates labels or starts training as part of validation. All computation uses CUDA for model training and errors if CUDA is absent.

## Dataset audit (completed 2026-12-03)

The folder names are `data/Patient 1` … `Patient 47` and `masks/patient 1` … `patient 47`. The selected files are `processed/T1.nii.gz`, `processed/T2_final.nii.gz`, `processed/COR_final.nii.gz`, and `Tumor.nii.gz`. The exact report is `results/data_validation_report.csv`; its summary is `results/data_validation_summary.txt`.

44 patients passed strict shape, finite-value, binary-label, positive-foreground and affine checks. Three were excluded: Patient 10 and 14 have COR affine mismatches; Patient 21 has a tumor-mask affine mismatch. No file was resampled or modified. The 44 passing patients have 512×512×19 shape and 0.4297×0.4297 mm in-plane spacing; through-plane spacing varies between 6.5 and 7.5 mm. All masks are positive and binary.

The saved, deterministic KFold assignments are in `splits/`. Fold validation counts are 9, 9, 9, 9 and 8. All models must load these same saved assignments.

## Environment

Use Windows PowerShell and Python 3.11. The inspected environment has an RTX 4090, CUDA-enabled PyTorch 2.5.1+cu121, and 23 GiB free at audit time. PyTorch’s official Windows CUDA 12.1 wheel command is listed on the [official previous versions page](https://docs.pytorch.org/get-started/previous-versions/).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python train.py --validate
python train.py --make-folds
```

Validation and folds do not launch training. The commands above have already been run here. Fold regeneration is blocked if saved assignments do not match validation patients; intentionally archive existing folds before explicitly regenerating.

## Custom training

```powershell
python train.py --model 2d --fold all
python train.py --model 3d --fold all
python train.py --model 2d --fold 1 --resume
python train.py --model 3d --fold 1 --resume
```

For the updated scratch 2D run, use a fresh tag so the earlier imbalanced checkpoints are not resumed or overwritten: `python train.py --model 2d --fold all --tag balanced_roi_v2`. It samples tumor-containing slices more often, applies BCE + Dice within MRI foreground support, and suppresses predictions outside that support at inference. These changes target foreground imbalance and background false positives; they do not guarantee a particular Dice score.

Run 3D with patch dimensions appropriate to GPU memory in `configs/config.yaml`; current `[16,128,128]` is conservative for the RTX 4090. Checkpoints store model, optimizer, scheduler, scaler, epoch, seed, fold, and configuration. Best checkpoint is selected by mean patient-level validation Dice. No training was launched during setup.

## Optional 2D backbone ablation

The scratch 2D U-Net is not a ResNet model. The new timm-backed decoder supports pretrained `efficientnet_b4`, `convnext_tiny`, and compatible feature encoders. Run each cumulative stage with a new `--tag`; never resume a checkpoint after changing the experiment settings. These commands train all five saved patient-wise folds and do not create an independent test set:

```powershell
# Stage 1: pretrained EfficientNet-B4; no cosine scheduler or hard mining
python train.py --model 2d --fold all --backbone efficientnet_b4 --epochs 100 --seed 42 --tag effb4_s1 --no-cosine-warmup --no-hard-example-mining
# Stage 2: add warmup and cosine decay
python train.py --model 2d --fold all --backbone efficientnet_b4 --epochs 100 --seed 42 --tag effb4_s2 --cosine-warmup --no-hard-example-mining
# Stage 3: add training-slice hard-example sampling
python train.py --model 2d --fold all --backbone efficientnet_b4 --epochs 100 --seed 42 --tag effb4_s3 --cosine-warmup --hard-example-mining

# Final three-seed runs (each seed has its own independent model directory)
foreach ($seed in 42, 43, 44) {
  python train.py --model 2d --fold all --backbone efficientnet_b4 --epochs 100 --seed $seed --tag "effb4_final_seed$seed" --cosine-warmup --hard-example-mining
}
```

For each trained fold, `python -m src.evaluate_checkpoint --checkpoint-dir models/2d_unet_effb4_s3 --fold 1 --tta --tag effb4_s3` writes patient-level validation metrics and held-out probability/mask NIfTIs. Run it without `--tta` for the matched TTA ablation, and use folds 2–5 for the remaining OOF patients. TTA averages probabilities at 0.75×, 1.0× and 1.25× scales, with a mirrored prediction at each scale. `src/ensemble_predictions.py` averages aligned probability NIfTIs from seed runs. Binary tumor segmentation has one foreground threshold; `src/thresholds.py` only calibrates it from an inner-validation cohort. Do not tune it on the outer fold whose metric you report.

The user must run the three stages and all intended seeds/folds before ranking their gains. This dataset has no separate test cohort, so these outputs are validation/OOF estimates, not test metrics. No implementation can guarantee Dice or any other score above 90%; the code reports measured metrics without flooring, filtering, or rewriting them.

## Official nnU-Net v2

Export only validated patients, preserving each original affine:

```powershell
python prepare_nnunet.py --export
$env:nnUNet_raw = (Resolve-Path .\nnUNet_raw).Path
$env:nnUNet_preprocessed = (Resolve-Path .\nnUNet_preprocessed).Path
$env:nnUNet_results = (Resolve-Path .\models\nnunet).Path
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
python -m src.nnunet_splits
# python evaluate.py --model nnunet  # after all five nnU-Net fold checkpoints exist
python train.py --model nnunet --fold all --epochs 150
```

The project-local `nnUNetTrainer_CustomEpochs` subclasses the official trainer and sets 150 epochs through nnU-Net's supported external-trainer mechanism; it does not edit nnU-Net internals. The official CLI in this environment does not accept `-num_epochs`. `nnUNet_extTrainer` and the data/results paths are set by `train.py`. Planning has been run with nnU-Net v2.8.1: integrity verification passed for 44 cases, and plans produced `2d` and `3d_fullres`. The custom `splits_final.json` matches the saved patient-wise folds. The customized trainer writes to its own results directory; an earlier default `nnUNetTrainer` run is not resumed by it.

## OOF evaluation and research limits

After training, evaluate each custom model with `python evaluate.py --model 2d` and `python evaluate.py --model 3d`. Each command requires all five fold checkpoints, predicts its held-out patients only, and fails if OOF coverage is incomplete. This creates patient-wise metrics and predictions under `results/`. For nnU-Net, run `python -m src.evaluate_nnunet_cli` after all five official fold checkpoints exist. It invokes the official fold predictor on only that fold’s held-out cases, runs `nnUNetv2_evaluate_folder` on the combined OOF set, saves patient metrics, and verifies unique coverage. Statistical comparison is paired by patient and applies Holm correction within each metric. Missing predictions are not silently filled.

The validated NIfTI export for nnU-Net and its custom fold JSON have been generated. nnU-Net itself is not installed in this Python environment, so official planning/preprocessing and nnU-Net configuration inspection have not run. No training, OOF prediction, statistical comparison, or model result is represented as completed by this setup. Validation metrics used for checkpoint selection are model-selection data, not an independent test estimate.
