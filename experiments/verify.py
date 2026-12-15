"""Check the archived metrics and replay the 4-session study if requested."""
import csv
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

folds = rows(root/'folds.csv')
assert len(folds) == 312
if (root/'strokes.npz').exists():
    a=np.load(root/'strokes.npz')
    assert a['D'].shape == (312,48,6) and a['H'].shape == (312,128)
    assert np.array_equal(np.bincount(a['y']), [12]*26)
    assert [ord(r['truth'])-65 for r in folds] == a['y'].tolist()
    extra=np.load(root/'extra.npz')
    bank=np.load(root.parent/'studio'/'letters.npz')['bank']
    assert np.allclose(np.concatenate([a['D'],extra['D']]),bank)
    print('Median processing time on 50 live letters:',np.median(extra['ms']),'ms')
counts=[]
for i in range(1,5):
    session = [r for r in folds if int(r['session'])==i]
    assert len(session)==78
    counts.append(sum(r['joint_net']==r['truth'] for r in session))
assert counts == [66,59,61,70]
print('Joint held-out counts:', counts, 'overall',sum(counts),'/ 312')
pilot = rows(root/'pilot.csv')
assert [sum(r[k]==r['truth'] for r in pilot) for k in ['processed5','transfer5']] == [8,15]
if '--replay' in sys.argv:
    import subprocess
    subprocess.run([sys.executable,str(root/'study.py')],check=True)
    replay=rows(root/'results'/'folds.csv')
    assert len(replay)==len(folds)
    for r,t in zip(folds,replay):
        assert all(r[k]==t[k] for k in ('session','trial','truth','joint_net','distance_net','DTW'))
    print('PASS: reproduced all archived fold predictions')
