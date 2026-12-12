import argparse
from src.nnunet_export import export_nnunet
p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');a=p.parse_args()
if a.export: print(export_nnunet('.'))
