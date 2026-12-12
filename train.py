import argparse, pathlib, json, csv
from src.data_validation import validate
from src.splits import make_folds

def main():
 p=argparse.ArgumentParser();p.add_argument('--validate',action='store_true');p.add_argument('--make-folds',action='store_true');p.add_argument('--model',choices=['2d','3d','nnunet']);p.add_argument('--fold',default='all');p.add_argument('--resume',action='store_true');p.add_argument('--backbone',default=None,help='2D timm encoder or scratch (e.g. efficientnet_b4, convnext_tiny, swin_tiny_patch4_window7_224)');p.add_argument('--epochs',type=int);p.add_argument('--seed',type=int);p.add_argument('--tag',default=None);p.add_argument('--hard-example-mining',action=argparse.BooleanOptionalAction,default=None);p.add_argument('--cosine-warmup',action=argparse.BooleanOptionalAction,default=None);a=p.parse_args()
 if a.validate:
  rows=validate('.');print(f"Valid {sum(x['valid'] for x in rows)} / {len(rows)}; report results/data_validation_report.csv")
 if a.make_folds:
  fs=make_folds('.',reuse=True);print(f"Generated/reused {len(fs)} verified patient-wise folds")
 if a.model:
  if a.model=='nnunet':
   from src.nnunet_training import train_nnunet
   train_nnunet('.',a.fold,epochs=a.epochs or 150,resume=a.resume)
  else:
   from src.training import run_fold
   run_fold(a.model,a.fold,'.',a.resume,a.backbone,a.epochs,a.seed,a.tag,a.hard_example_mining,a.cosine_warmup)
if __name__=='__main__':main()
