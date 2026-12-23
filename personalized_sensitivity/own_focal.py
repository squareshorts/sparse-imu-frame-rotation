import os
os.environ['OPENBLAS_NUM_THREADS']='1'
exec(open('final_analysis.py').read().split('rows=[];per=[]')[0])
from strengthening.run_orientation_baselines_fold import _kabsch_row,_phase_signature
Q=pd.read_csv('qc_windows.csv').set_index(['subject','source_window']).current_cycle_last_phase
with np.load('camargo_external.npz') as d:
    complete=np.array([Q.loc[(s,int(w))]>=50 for s,w in zip(d['subject_names'],d['source_window'])])
rows=[]
for limited in (False,True):
 X,T,g,D,S,F,bad=P
 if limited:X=X[:,:,:51,:]
 for fold in sorted(set(F)):
  tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad);ct,_=split(g,np.flatnonzero(tr),bad)
  assert complete[c].all()
  if limited:ct=ct[complete[ct]]
  j=0;task=TASKS[j];sen=PRIMARY_TASKS[task]['sensors'];targ=(0,1)
  m=fit('ridge',X,T,g,D,S,tr & complete if limited else tr,targ,sen,j,fold,True)
  tm=build_training_templates(X[tr&complete] if limited else X[tr],g[tr&complete] if limited else g[tr],sen)
  for fk in ('sensor','registered'):
   def mk(c):
    return {(int(s),q): np.eye(3) if fk=='sensor' else _kabsch_row(_phase_signature(X[c][g[c]==s,q]),tm[q]).T for s in np.unique(g[c]) for q in sen}
   fr,frt=mk(c),mk(ct)
   Jc=jac(m,X[c],fr,g[c],sen,D[c],S[c]);Jt=jac(m,X[ct],frt,g[ct],sen,D[ct],S[ct])
   Gt=np.mean([gram(Jt[g[ct]==s]) for s in np.unique(g[ct])],0)
   p=lambda x:m.predict(engineered_features(x,sen,D[e],S[e])).astype(float)
   p0=p(X[e]); Z=(U*15).reshape(-1,6)
   RR=np.stack([p(rot(X[e],z.reshape(2,3),fr,g[e],sen)) for z in Z])
   for s in np.unique(g[e]):
    for subset,good in [('original',np.ones(len(e),bool)),('focal',complete[e])]:
     if limited and subset=='original':continue
     ii=(g[e]==s)&good; assert ii.any()
     o=np.sqrt(((RR[:,ii,0]-p0[ii,0])**2).mean(1))
     er=np.sqrt(((RR[:,ii,0]-T[e][ii,0])**2).mean(1))-np.sqrt(((p0[ii,0]-T[e][ii,0])**2).mean())
     own=score(gram(Jc[g[c]==s])[0],Z);gp=score(Gt[0],Z)
     rows.append(dict(limited=limited,subset=subset,frame=fk,subject=int(s),n=ii.sum(),own=spearmanr(own,o).statistic,group=spearmanr(gp,o).statistic,own_err=spearmanr(own,er).statistic,own_mae=abs(own-o).mean(),group_mae=abs(gp-o).mean()))
  print('limited',limited,'fold',fold,flush=True)
d=pd.DataFrame(rows);d.to_csv('own_focal_participants.csv',index=False)
res=[]
for k,s in d.groupby(['limited','subset','frame']):
 dif=(s.own-s.group).to_numpy();ix=np.random.default_rng(8).integers(0,len(s),(5000,len(s)))
 res.append(dict(zip(['limited','subset','frame'],k))|{'n':s.n.sum(),'subjects':len(s),'own':s.own.mean(),'group':s.group.mean(),'diff':dif.mean(),'lo':np.quantile(dif[ix].mean(1),.025),'hi':np.quantile(dif[ix].mean(1),.975),'own_err':s.own_err.mean(),'own_mae':s.own_mae.mean(),'group_mae':s.group_mae.mean()})
s=pd.DataFrame(res);s.to_csv('own_focal_summary.csv',index=False); print(s.round(3).to_string(index=False))
