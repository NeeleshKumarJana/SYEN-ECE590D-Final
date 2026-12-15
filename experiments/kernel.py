"""Rebuild the laptop letter scores independently of the supplied coefficients."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'studio'))
from recognition import distances,bank,coef

def main():
    with np.load(root/'strokes.npz') as a, np.load(root/'extra.npz') as b:
        x=np.concatenate([a['D'],b['D']])
        y=np.concatenate([a['y'],b['y']]).astype(int)
    if bank is not None: assert np.allclose(x,bank)
    matrix=np.exp(-np.stack([distances(v,x) for v in x])/60.)
    fitted=np.linalg.solve(matrix+.1*np.eye(len(x)),np.eye(26)[y])
    if coef is not None: np.testing.assert_allclose(fitted,coef,atol=1e-5)
    (root/'results').mkdir(exist_ok=True)
    np.savez_compressed(root/'results'/'letters.npz',bank=x,coef=fitted)
    print('PASS: built the 362-example kernel model')
if __name__=='__main__':
    main()
