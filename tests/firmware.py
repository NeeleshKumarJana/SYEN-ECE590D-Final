"""Compile portable kernels. Raw sensor encoding requires the original calibration."""
from pathlib import Path
import subprocess, tempfile, shutil
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temp:
    src=Path(temp)/'src'
    shutil.copytree(root/'firmware'/'SyenFeatures',src)
    if not (src/'Bank.h').exists():
        import numpy as np
        rng=np.random.default_rng(590)
        work=Path(temp)/'synthetic'
        work.mkdir()
        shutil.copy(root/'experiments'/'study.py',work)
        y=np.tile(np.arange(26),12)
        signals=rng.normal(size=(26,48,6))
        D=signals[y]+rng.normal(scale=.25,size=(312,48,6))
        H=rng.normal(size=(312,128))
        np.savez(work/'strokes.npz',D=D,H=H,y=y)
        import sys
        print('Synthetic test fixtures only. No performance evaluation.', flush=True)
        subprocess.run([sys.executable,str(work/'study.py')],check=True,stdout=subprocess.DEVNULL)
        shutil.copy(work/'results'/'Bank.h',src)
    if not (src/'LocalHead.h').exists():
        # Omit only the calibration-dependent function in this temporary test copy.
        (src/'LocalHead.h').write_text('// No raw encoding in host tests.\n')
        path=src/'Signal.h'
        code=path.read_text()
        assert code.count('inline void encode()')==1
        path.write_text(code.split('inline void encode()')[0]+'}\n')
    target=src/'check.exe'
    subprocess.run(['g++','-std=c++17','-O2','-I',str(src),str(root/'tests'/'firmware.cpp'),'-o',str(target)],check=True)
    subprocess.run([str(target)],check=True)
