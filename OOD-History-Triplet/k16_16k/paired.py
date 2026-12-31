import numpy as np
def paired(v):
 rng=np.random.default_rng(42)
 samples=[];null=[];d=v.mean()
 for _ in range(20):
  ix=rng.integers(len(v),size=(1000,len(v)))
  signs=2*rng.integers(2,size=(1000,len(v)),dtype=np.int8)-1
  samples.append(v[ix].mean(1))
  null.append((signs*v).mean(1))
 p=(1+int(np.sum(np.abs(np.concatenate(null))>=abs(d)-1e-10)))/20001
 return dict(pp=float(d),ci95=np.percentile(np.concatenate(samples),[2.5,97.5]).tolist(),p=p)
def holm(items):
 seq=sorted(items,key=lambda i:i['p'])
 peak=0
 for i,y in enumerate(seq):
  peak=max(peak,min(1.,y['p']*(len(seq)-i)))
  y['holm_p']=peak
