import nibabel as nib, numpy as np, pathlib, csv, json, argparse, re
from collections import Counter

def patient_key(name):
    m=re.search(r'(\d+)$',name)
    return (int(m.group(1)) if m else 10**9,name.lower())

def validate(root='.', config=None):
    root=pathlib.Path(root)
    if config:
        import yaml
        cfg=yaml.safe_load(pathlib.Path(config).read_text(encoding='utf-8'))
        data_root=root/cfg['data_root']; mask_root=root/cfg['mask_root']
        modality_paths=cfg['modalities']; mask_name=cfg['mask_filename']
    else:
        data_root=root/'data'; mask_root=root/'masks'
        modality_paths={'T1':'processed/T1.nii.gz','T2':'processed/T2_final.nii.gz','COR':'processed/COR_final.nii.gz'}; mask_name='Tumor.nii.gz'
    patients=sorted([p for p in data_root.iterdir() if p.is_dir()],key=lambda p:patient_key(p.name))
    rows=[]
    for d in patients:
        pid=d.name
        md=mask_root/pid.lower()
        paths={k:d/v for k,v in modality_paths.items()}; paths['MASK']=md/mask_name
        issues=[]; arrays={}; ref_shape=None; ref_aff=None; spacing=None; fg=0; labels=''
        for mod,path in paths.items():
            if not path.is_file():
                issues.append(f'MISSING {path}'); continue
            try:
                img=nib.load(str(path)); arr=np.asanyarray(img.dataobj)
                if arr.ndim!=3: issues.append(f'{path}: expected 3D, got {arr.shape}')
                if not np.isfinite(arr).all(): issues.append(f'{path}: NaN or Inf values')
                zoom=img.header.get_zooms()[:3]
                if len(zoom)!=3 or not np.isfinite(zoom).all() or min(zoom)<=0: issues.append(f'{path}: invalid voxel spacing {zoom}')
                if ref_shape is None: ref_shape=img.shape; ref_aff=img.affine; spacing=zoom
                else:
                    if img.shape!=ref_shape: issues.append(f'{path}: shape {img.shape} differs from T1 {ref_shape}')
                    if not np.allclose(img.affine,ref_aff,rtol=1e-5,atol=1e-4):
                        delta=float(np.max(np.abs(img.affine-ref_aff)))
                        issues.append(f'{path}: affine differs from T1 (max abs difference {delta:.6g})')
                if mod!='MASK': arrays[mod]=arr
                else:
                    uniq=np.unique(arr); labels=','.join(map(str,uniq[:30].tolist()))
                    if not np.isin(uniq,[0,1]).all(): issues.append(f'{path}: expected binary 0/1 mask, found [{labels}]')
                    fg=int(np.count_nonzero(arr==1))
                    if fg==0: issues.append(f'{path}: empty tumor mask')
            except Exception as e: issues.append(f'{path}: NIfTI load error: {type(e).__name__}: {e}')
        # Check signal overlap to catch gross misalignment among co-gridded modalities.
        if all(k in arrays for k in ('T1','T2','COR')):
            supports={k:np.isfinite(a)&(a!=0) for k,a in arrays.items()}
            base=supports['T1']
            for k in ('T2','COR'):
                union=np.count_nonzero(base|supports[k]); inter=np.count_nonzero(base&supports[k])
                if union and inter/union < .05: issues.append(f'{paths[k]}: brain support overlap with T1 is only {inter/union:.4f}')
        rows.append({'patient_id':pid,'valid':not issues,'shape':json.dumps(ref_shape),'spacing_mm':json.dumps([float(x) for x in spacing] if spacing else None),'tumor_voxels':fg,'mask_values':labels,'issues':' | '.join(issues),'paths':json.dumps({k:str(v) for k,v in paths.items()})})
    out=root/'results'; out.mkdir(parents=True,exist_ok=True)
    with (out/'data_validation_report.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    ok=[r for r in rows if r['valid']]; bad=[r for r in rows if not r['valid']]
    try:
        import torch
        gpu=f'{torch.cuda.get_device_name(0)}; free={torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB; total={torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB' if torch.cuda.is_available() else 'CUDA unavailable'
    except Exception as e: gpu=f'GPU inspection unavailable: {e}'
    lines=[f'GPU: {gpu}',f'Patients discovered: {len(rows)}',f'Valid patients: {len(ok)}',f'Invalid patients: {len(bad)}',f'Empty masks: {sum("empty tumor mask" in r["issues"] for r in rows)}',f'Geometry/alignment mismatches: {sum("affine differs" in r["issues"] or "shape" in r["issues"] for r in rows)}','Tumor voxel distribution (valid patients):']
    for r in rows:
        if r['valid']: lines.append(f"  {r['patient_id']}: {r['tumor_voxels']:,} voxels; spacing {r['spacing_mm']} mm")
    lines.append('Invalid patient details:')
    lines += [f"  {r['patient_id']}: {r['issues']}" for r in bad]
    (out/'data_validation_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--config'); args=ap.parse_args(); rows=validate(args.root,args.config)
    print(f"valid={sum(r['valid'] for r in rows)} invalid={sum(not r['valid'] for r in rows)}")
    for r in rows:
        if not r['valid']: print(r['patient_id'],r['issues'])
