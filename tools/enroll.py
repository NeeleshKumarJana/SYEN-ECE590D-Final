"""Record personal infinity gestures locally without changing letter training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studio'))
import studio as s
import numpy as np

def main():
    dest=s.base/'submit.npy'
    samples=list(s.gestures)
    s.connect(sys.argv[1] if len(sys.argv)>1 else '')
    try:
        while input('Enter to record infinity, q to finish: ').strip().lower()!='q':
            frames=[]
            def receive(event):
                if event.get('phase')=='GO':
                    print('Draw infinity now, then hold still.',flush=True)
                if 'trace' in event:
                    frames.append(event['trace'])
            try:
                s.capture({},receive)
            except ValueError as exc:
                print(exc)
                continue
            if frames and input('Keep this example? [y/N] ').lower()=='y':
                samples.append(frames[-1])
                tmp=dest.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.save(f,np.asarray(samples,dtype=float),allow_pickle=False)
                tmp.replace(dest)
                print('Saved',len(samples),'examples.')
    finally:
        s.port.close()
if __name__=='__main__':
    main()
