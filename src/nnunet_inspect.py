"""Print and record official nnU-Net plans/configuration after planning."""
from pathlib import Path
import json
def inspect(root='.'):
 p=Path(root)/'nnUNet_preprocessed/Dataset501_BrainTumor/nnUNetPlans.json'
 if not p.exists():raise FileNotFoundError(f'Run nnUNetv2_plan_and_preprocess first: {p}')
 d=json.loads(p.read_text(encoding='utf-8-sig')); configs=d.get('configurations',{}); report={'plans_file':str(p),'plans_name':d.get('plan_name'),'dataset_name':d.get('dataset_name'),'configurations':{k:{'patch_size':v.get('patch_size'),'spacing':v.get('spacing'),'batch_size':v.get('batch_size'),'architecture':v.get('architecture',{}).get('network_class_name')} for k,v in configs.items()}}
 out=Path(root)/'results/nnunet_plans_inspection.json';out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report
if __name__=='__main__':inspect()
