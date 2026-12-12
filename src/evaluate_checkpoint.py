"""Patient-level validation metrics for one saved fold experiment."""
import argparse, csv, json
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from .dataset import rows_for
from .inference import _predict_patient
from .metrics import patient_metrics


def evaluate_fold(root, checkpoint_dir, fold, model="2d", tta=False, threshold=.5, tag=None):
    root=Path(root); assignments=json.loads((root/"splits/all_folds.json").read_text(encoding="utf-8-sig"))
    f=assignments["folds"][int(fold)-1]; rows=rows_for(root); device="cuda" if torch.cuda.is_available() else "cpu"
    if device!="cuda": raise RuntimeError("CUDA unavailable; refusing silent CPU evaluation")
    cp=Path(checkpoint_dir); cp=cp if cp.is_absolute() else root/cp
    state=torch.load(cp/f"fold_{fold}"/"best.pt",map_location=device,weights_only=False); records=[]; predictions={}
    for pid in f["validation_patient_ids"]:
        probability=_predict_patient(state,model,rows[pid],device,tta=tta)
        predictions[pid]=probability
        ref_img=nib.load(rows[pid]["MASK"]); reference=np.asanyarray(ref_img.dataobj)>0
        metrics=patient_metrics(probability>=threshold,reference,ref_img.header.get_zooms()[:3])
        records.append({"fold":fold,"patient_id":pid,"threshold":threshold,"tta":tta,**metrics})
    if not records: raise RuntimeError("No validation patients were evaluated")
    tag=tag or cp.name; out=root/"results/metrics";out.mkdir(parents=True,exist_ok=True)
    path=out/f"{tag}_fold_{fold}{'_tta' if tta else ''}.csv"
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    pred_dir=root/"results/oof_predictions"/tag/f"fold_{fold}";pred_dir.mkdir(parents=True,exist_ok=True)
    for pid,probability in predictions.items():
        image=nib.load(rows[pid]["T1"]);header=image.header.copy();name=pid.replace(" ","_")
        nib.save(nib.Nifti1Image(probability.astype(np.float32),image.affine,header),pred_dir/f"{name}_prob.nii.gz")
        nib.save(nib.Nifti1Image((probability>=threshold).astype(np.uint8),image.affine,header),pred_dir/f"{name}_mask.nii.gz")
    return path,records


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--checkpoint-dir",required=True);parser.add_argument("--fold",type=int,required=True);parser.add_argument("--model",choices=("2d","3d"),default="2d");parser.add_argument("--tta",action="store_true");parser.add_argument("--threshold",type=float,default=.5);parser.add_argument("--tag")
    args=parser.parse_args();path,rows=evaluate_fold(".",args.checkpoint_dir,args.fold,args.model,args.tta,args.threshold,args.tag)
    print(f"Saved {len(rows)} patient metrics: {path}")
    print("mean DSC=%.4f, mean IoU=%.4f"%(np.mean([r["dice"] for r in rows]),np.mean([r["iou"] for r in rows])))
