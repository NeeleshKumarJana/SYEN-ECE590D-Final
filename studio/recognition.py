"""Frozen score fusion. Same normalized 48 x 6 motion representation for all symbols."""
from pathlib import Path
import numpy as np
import os
base=Path(__file__).resolve().parent
letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
def distances(x,templates):
    row=np.full((49,len(templates)),np.inf)
    row[0]=0
    for i in range(48):
        nex=np.full_like(row,np.inf)
        a,b=max(0,i-8),min(48,i+9)
        cost=((templates[:,a:b]-x[i])**2).sum(axis=2)
        for j in range(a,b):
            nex[j+1]=cost[:,j-a]+np.minimum(np.minimum(row[j],row[j+1]),nex[j])
        row=nex
    return row[-1]
bank=coef=None
if (base/'letters.npz').is_file():
    with np.load(base/'letters.npz') as z:
        bank=z['bank']
        coef=z['coef']
    assert bank.shape==(362,48,6) and coef.shape==(362,26)
def read_gesture(file):
    if file.stat().st_size>2_000_000:raise ValueError('Unexpected gesture file size')
    x=np.load(file,allow_pickle=False)
    if not isinstance(x,np.ndarray) or x.ndim!=3 or x.shape[1:]!=(48,6) or not 1<=len(x)<=512 or not np.isfinite(x).all():
        raise ValueError('Expected saved 48 x 6 IMU strokes')
    return np.unique(x,axis=0)
def discover():
    local=base/'submit.npy'
    if local.is_file():
        try:return read_gesture(local)
        except Exception as e:print('Unable to read',local,e)
    return np.empty((0,48,6))
def classify(x,joint,gestures,protected=False):
    if joint not in letters or len(joint)!=1:raise ValueError('Invalid board prediction')
    if bank is None:
        return ('retry','') if protected else ('letter',joint)
    dist=distances(x,bank)
    scores=np.exp(-dist/60.)@coef
    scores[letters.index(joint)]+=.10
    letter=letters[int(np.argmax(scores))]
    if len(gestures):
        # Class 27 uses a distance ratio against the nearest recorded letter.
        # A second nearby gesture prevents a single outlier dominating.
        g=np.sort(distances(x,gestures))
        ratio=g[min(1,len(g)-1)]/max(float(dist.min()),1e-8)
        if ratio<(.95 if protected else .78):return 'submit',''
        if ratio<1.03:return 'retry',''
    if protected:return 'retry',''
    return 'letter',letter
