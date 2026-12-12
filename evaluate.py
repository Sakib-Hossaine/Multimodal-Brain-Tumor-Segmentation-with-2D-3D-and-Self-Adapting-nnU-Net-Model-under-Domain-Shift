import argparse
from pathlib import Path
import numpy as np
from src.plotting import plot_all
from src.statistical_analysis import analyze
from src.evaluation import evaluate
from src.evaluate_nnunet import evaluate_nnunet


def report_custom(model, checkpoint_dir=None):
    records = evaluate('.', model, checkpoint_dir)
    folder = Path(checkpoint_dir).name if checkpoint_dir else (
        '2d_unet_foreground_v2' if model == '2d' and Path('models/2d_unet_foreground_v2').exists()
        else ('2d_unet' if model == '2d' else '3d_unet'))
    metric_tag = folder if folder not in ('2d_unet', '3d_unet') else f'{model}_unet'
    print(f"OOF patients: {len(records)}")
    print(f"Mean patient Dice: {np.mean([r['dice'] for r in records]):.4f}")
    print(f"Mean patient IoU: {np.mean([r['iou'] for r in records]):.4f}")
    print(f"Metrics: results/metrics/{metric_tag}_metrics.csv")
    print(f"Predictions: results/oof_predictions/{folder}/")


parser=argparse.ArgumentParser()
parser.add_argument('--all',action='store_true')
parser.add_argument('--plots',action='store_true')
parser.add_argument('--statistics',action='store_true')
parser.add_argument('--model',choices=['2d','3d','nnunet'])
parser.add_argument('--checkpoint-dir',help='Checkpoint root, e.g. models/2d_unet_foreground_v2')
args=parser.parse_args()

if args.model in ('2d','3d'):
    report_custom(args.model,args.checkpoint_dir)
if args.model=='nnunet':
    evaluate_nnunet('.')
if args.all:
    for model in ('2d','3d'):
        report_custom(model,args.checkpoint_dir if model=='2d' else None)
    evaluate_nnunet('.')
    analyze('.')
    plot_all('.')
if args.plots:
    plot_all('.')
if args.statistics:
    analyze('.')
