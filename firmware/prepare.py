import os, json, math, hashlib, sys
from pathlib import Path
here=Path(__file__).resolve().parent/'SyenFeatures'
def render(cfg):
    if int(cfg['channels'])!=13 or set(cfg['labels'])!=set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        raise ValueError('Expected 13 OnHW channels and 52 letter labels')
    header='#pragma once\n'
    for name,key in [('inMean','mean'),('inSD','std')]:
        if len(cfg[key])!=13:raise ValueError('Wrong '+key+' length')
        values=[float(cfg[key][i]) for i in (0,1,2,6,7,8)]
        if not all(math.isfinite(x) and (key!='std' or x>0) for x in values): raise ValueError('Invalid '+key)
        header+='static const float '+name+'[]={'+','.join('%.9ef'%x for x in values)+'};\n'
    labels=list(cfg["labels"])
    if len(labels)!=52:raise ValueError("Invalid label map")
    header+='static const int classId[]={'+','.join(str(labels.index(c)) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')+'};\n'
    header+='static const char allLabels[]="'+''.join(labels)+'";\n'
    return header
def main():
    root=Path(os.getenv('SYEN_ROOT',r'C:\Syen_590D'))
    path=root/'configs/onhw_fold0_trainval.json'
    header=render(json.loads(path.read_text(encoding='utf-8-sig')))
    header+='#define AZ_CFG "'+hashlib.sha256(header.encode()).hexdigest()[:16]+'"\n'
    if (here/'LocalHead.h').exists() and (here/'LocalHead.h').read_text()!=header:
        raise ValueError("Configuration changed. Back up and remove the conflicting header first.")
    if 'fa980606c916e012' not in header or ''.join(json.loads(path.read_text(encoding="utf-8-sig"))['labels'])[:26]!='ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        raise ValueError("Training configuration or label order mismatch")
    tmp=here/'LocalHead.tmp'
    tmp.write_text(header,encoding='ascii')
    tmp.replace(here/'LocalHead.h')
    print('PASS - Configuration hash verified. Six channel means and standard deviations imported.')
    print('Open',here/'SyenFeatures.ino')
if __name__=='__main__':
    try:main()
    except Exception as e:sys.exit('STOP - do not upload. '+str(e))
