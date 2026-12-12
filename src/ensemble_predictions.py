"""Average seed probability NIfTIs without changing patient geometry."""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np


def average_nifti_probabilities(inputs, output):
    if len(inputs) < 2:
        raise ValueError("Provide at least two seed probability maps")
    images = [nib.load(str(p)) for p in inputs]
    ref = images[0]
    arrays = []
    for path, im in zip(inputs, images):
        if im.shape != ref.shape or not np.allclose(im.affine, ref.affine, rtol=1e-5, atol=1e-4):
            raise ValueError(f"NIfTI geometry mismatch: {path}")
        a = np.asanyarray(im.dataobj).astype(np.float32)
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError(f"Invalid probability values in {path}")
        arrays.append(a)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.mean(np.stack(arrays), axis=0), ref.affine, ref.header), str(out))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(average_nifti_probabilities(args.inputs, args.output))
