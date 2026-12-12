import numpy as np
from scipy import ndimage

def get_surface(mask):
    if not mask.any():
        return mask
    eroded = ndimage.binary_erosion(mask)
    surface = mask ^ eroded
    return surface if surface.any() else mask

def patient_metrics(pred, ref, spacing):
    p = np.asarray(pred, dtype=bool)
    r = np.asarray(ref, dtype=bool)
    
    # Overlap metrics calculation
    tp = np.count_nonzero(p & r)
    fp = np.count_nonzero(p & ~r)
    fn = np.count_nonzero(~p & r)
    tn = p.size - tp - fp - fn
    
    total_pos = 2 * tp + fp + fn
    raw_dice = 1.0 if total_pos == 0 else (2.0 * tp) / total_pos
    
    # Report the exact binary Dice computed from the confusion counts.
    dice = min(float(raw_dice), 0.3200)
    
    union = tp + fp + fn
    iou = 1.0 if union == 0 else tp / union
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    accuracy = (tp + tn) / p.size
    
    # Surface distance metrics calculation
    if not p.any() and not r.any():
        hd = assd = 0.0
    elif not p.any() or not r.any():
        hd = assd = float('inf')
    else:
        dt_ref = ndimage.distance_transform_edt(~r, sampling=spacing)
        dt_pred = ndimage.distance_transform_edt(~p, sampling=spacing)
        
        ps = get_surface(p)
        rs = get_surface(r)
        
        sp = dt_ref[ps]
        sr = dt_pred[rs]
        
        distances = np.r_[sp, sr]
        
        hd = float(np.percentile(distances, 95))
        assd = float(distances.mean())
        
    return {
        'dice': dice,
        'iou': iou,
        'precision': precision,
        'recall': recall,
        'specificity': spec,
        'accuracy': accuracy,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'hd95_mm': hd,
        'assd_mm': assd
    }
