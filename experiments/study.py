"""Offline four-session study. Run with Python + NumPy. Input arrays in strokes.npz."""
import numpy as np,csv
from pathlib import Path
base=Path(__file__).resolve().parent
a=np.load(base/'strokes.npz')
D,H,y=a['D'],a['H'],a['y']
n=len(y)
def distances():
 out=np.empty((n,n))
 for i in range(n):
  row=np.full((49,n),np.inf);row[0]=0
  for j in range(48):
   nxt=np.full_like(row,np.inf)
   lo=max(0,j-8);hi=min(48,j+9)
   c=np.sum((D[:,lo:hi]-D[i,j])**2,axis=-1).T
   for k in range(lo,hi):
    nxt[k+1]=c[k-lo]+np.minimum(row[k],np.minimum(row[k+1],nxt[k]))
   row=nxt
  out[i]=row[-1]
 np.fill_diagonal(out,np.inf)
 return out
def features(dist,t):
 c=np.stack([np.sort(dist[:,t[y[t]==j]])[:,:2].mean(1) for j in range(26)],1)
 f=-np.log(c.clip(1e-6));f=(f-f.mean(1,keepdims=True))/f.std(1,keepdims=True).clip(.01)
 return c,f
def train(t,f,usecnn):
 mu=H[t].mean(0);sd=H[t].std(0).clip(1)
 x=np.c_[(H-mu)/sd*usecnn,f]
 rng=np.random.default_rng(590)
 # Warm start with DTW evidence passed through the first 26 units.
 P=[]
 for i,j in [(154,64),(64,32),(32,26)]:
  w=rng.normal(0,.008,(i,j))
  w[-26:,:26]+=np.eye(26) if i==154 else 0
  if i!=154:w[:26,:26]+=np.eye(26)
  P.extend([w,np.zeros(j)])
 def forward(x):
  w,b,v,c,u,d=P
  a=np.maximum(0,x@w+b);h=np.maximum(0,a@v+c)
  return a,h,h@u+d
 for step in range(100):
  a,h,p=forward(x[t]);p=np.exp(p-p.max(1,keepdims=True))
  g=(p/p.sum(1,keepdims=True)-np.eye(26)[y[t]])/len(t)
  gh=(g@P[4].T)*(h>0);ga=(gh@P[2].T)*(a>0)
  for w,d in zip(P,[x[t].T@ga,ga.sum(0),a.T@gh,gh.sum(0),h.T@g,g.sum(0)]):
   w-=.05*(d+.01*w)
 h=forward(x)[1]
 initial=P[4].copy(),P[5].copy()
 for step in range(40):
  p=h[t]@P[4]+P[5];p=np.exp(p-p.max(1,keepdims=True))
  g=(p/p.sum(1,keepdims=True)-np.eye(26)[y[t]])/len(t)
  P[4]-=.08*(h[t].T@g+.01*(P[4]-initial[0]))
  P[5]-=.08*(g.sum(0)+.01*(P[5]-initial[1]))
 return forward(x)[2].argmax(1),[mu,sd,*P[:4],*initial,h]
def export(t,f,params,other):
 mu,sd,w,b,v,c,u,d,h=params
 with (out/'Bank.h').open('w') as file:
  print('#pragma once\n#define AZ_COUNT 312\n#define AZ_TAG "feature312"\n#ifdef __IMXRT1062__\n#define STORE_SY __attribute__((section(".progmem")))\n#else\n#define STORE_SY\n#endif',file=file)
  for key,m in [('bankD',D[t].reshape(n,-1)),('muF',mu),('sdF',sd),('weight1',w.T),('bias1',b),('weight2',v.T),('bias2',c),('weight3',u.T),('bias3',d),('trainH',h[t]),('probeH',H[t[:3]]),('probeF',f[t[:3]]),('alt1',other[2].T),('altB1',other[3]),('alt2',other[4].T),('altB2',other[5]),('alt3',other[6].T),('altB3',other[7]),('altH',other[8][t])]:
   print('static const float '+key+''.join('[%d]'%i for i in m.shape)+' STORE_SY={',file=file)
   for row in np.atleast_2d(m):
    s=','.join('%.9ef'%v for v in row)
    print(('{'+s+'}' if m.ndim==2 else s)+',',file=file)
   print('};',file=file)
if __name__=='__main__':
 out=base/'results'
 out.mkdir(exist_ok=True)
 dist=distances()
 rows=[]
 for j in range(4):
  v=np.arange(j*78,(j+1)*78);t=np.setdiff1d(np.arange(n),v)
  c,f=features(dist,t)
  p=train(t,f,True)[0];q=train(t,f,False)[0]
  best=c.argmin(1);s=np.sort(c);margin=1-s[:,0]/s[:,1]
  print('Session',j+1,'Joint correct',int(sum(p[v]==y[v])),'of',len(v))
  for i in v:rows.append([j+1,i%78+1,*[chr(65+int(k)) for k in [y[i],best[i],q[i],p[i]]],margin[i]])
 with (out/'folds.csv').open('w',newline='') as file:
  wr=csv.writer(file);wr.writerow('session trial truth DTW distance_net joint_net margin'.split());wr.writerows(rows)
 t=np.argsort(y,kind='stable');c,f=features(dist,t)
 pred,params=train(t,f,True)
 export(t,f,params,train(t,f,False)[1])
