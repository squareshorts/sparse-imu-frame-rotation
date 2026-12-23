"""Exact repeated sample check in original Stanford benchmark windows.
Requires prepared camargo_external.npz and Camargo_levelground.h5."""
import json, h5py, numpy as np, pandas as pd
from itertools import combinations
d=np.load('camargo_external.npz')
rows=[]
with h5py.File('Camargo_levelground.h5') as f:
 cols=json.loads(f.attrs['columns'])
 idx=[i for i,v in enumerate(cols) if '_Accel_' in v or '_Gyro_' in v]
 assert len(idx)==24
 for sid in np.unique(d['subject_names']):
  w=d['source_window'][d['subject_names']==sid]
  good=w[~((sid=='AB25')&(w==0))]
  S={int(j):set(map(tuple,f[sid][int(j)][:,:][idx,:].T)) for j in w}
  for i,j in combinations(w,2):
   if len(S[int(i)]&S[int(j)]):
    rows.append(dict(participant=sid,left=i,right=j,n_equal=len(S[int(i)]&S[int(j)]),retained_both=i in good and j in good,cross_cal_eval=(i in good[:3] and j in good[3:]) or (j in good[:3] and i in good[3:])))
p=pd.DataFrame(rows)
p.to_csv('raw_sample_overlap.csv',index=False)
print(p.to_string(index=False))
assert not p.cross_cal_eval.any()
