from pathlib import Path
import argparse,hashlib,sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

p=argparse.ArgumentParser()
p.add_argument("--repo",type=Path,default=Path("../imu"))
p.add_argument("--camargo",type=Path,default=Path("camargo_external.npz"))
p.add_argument("--out",type=Path,default=Path("results"))
p.add_argument("--step",type=float,default=2.5)
args=p.parse_args()
code=args.repo.resolve()/"analysis_code"
sys.path.insert(0,str(code))
from src.confirmatory.data import load_study_data
from src.confirmatory.folds import load_outer_folds
from src.confirmatory.orientation import make_augmented_training_set
from src.confirmatory.features import engineered_features
from src.confirmatory.constants import PRIMARY_TASKS
from strengthening.run_rotation_matrix_v2 import WeightedRidge
from strengthening.run_orientation_baselines_fold import (
    build_training_templates, template_register, functional_frame, _kabsch_row, _phase_signature)

TASKS=['knee_two','ankle_two']
STEP=args.step
assert 0 < STEP < 7.5
def verify(path,want):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=want: raise RuntimeError(actual)
def load_virt():
    path=code/"data/processed/strict_parameters.npz"
    verify(path,"f75bc8ca9c9cad0a6d4b853b7fd55d3637e5a485dbfdb9f27fa18405cdd2db9e")
    d=load_study_data(path)
    return d.X,d.T,d.subjects,d.durations,d.speeds,load_outer_folds(code/"protocol/outer_folds.csv",d.subjects),np.zeros(len(d.X),bool)
def load_phys():
    with np.load(args.camargo,allow_pickle=False) as d:
        assert len(d['X'])==248 and len(np.unique(d['subjects']))==19
        bad=(d['subject_names']=='AB25')&(d['source_window']==0)
        assert bad.sum()==1
        return tuple(d[k] for k in ('X','T','subjects','durations','speeds','outer_fold'))+(bad,)
def rot(x,vector,frames,groups,sensors):
    y=x.copy()
    for sid in np.unique(groups):
        ii=np.flatnonzero(groups==sid)
        for k,s in enumerate(sensors):
            axis=vector[k]@frames[int(sid),s]
            R=Rotation.from_rotvec(np.deg2rad(axis)).as_matrix()
            y[ii,s,:,:3]=x[ii,s,:,:3]@R.T
            y[ii,s,:,3:]=x[ii,s,:,3:]@R.T
    return y
def reg(x,Xcal,g,Gcal,sensors,templates):
    y=x.copy()
    for sid in np.unique(g):
        ii=np.flatnonzero(g==sid)
        for s in sensors:
            R=_kabsch_row(_phase_signature(Xcal[Gcal==sid,s]),templates[s])
            y[ii,s,:,:3]=x[ii,s,:,:3]@R
            y[ii,s,:,3:]=x[ii,s,:,3:]@R
    return y
def cases():
    yield 0.,-1,'none',0,np.zeros((2,3))
    for angle in (7.5,15.):
        for ax in range(3):
            for pair in ('first','second','opposing','same'):
                for sign in (-1,1):
                    z=np.zeros((2,3))
                    # Equal largest per-sensor rotation at each test angle.
                    z[:,ax]=sign*angle*np.array({'first':[1,0],'second':[0,1],'opposing':[1,-1],'same':[1,1]}[pair])
                    yield angle,ax,pair,sign,z
def models_for(X,T,g,D,S,tr,targ,sensors,j,fold,isphys):
    seed=(20260907+int(fold)*2000000+100*10000+j if not isphys else 20260907+int(fold)*100000+len(TASKS[j])*1000+100)
    xt,yt,gt,dt,st=make_augmented_training_set(X[tr],T[tr][:,targ],g[tr],D[tr],S[tr],sensors,10.,5,seed)
    f=engineered_features(xt,sensors,dt,st)
    aug=WeightedRidge(100).fit(f,yt,np.full(len(f),1/6))
    templates=build_training_templates(X[tr],g[tr],sensors)
    norm=WeightedRidge(100).fit(engineered_features(template_register(X[tr],g[tr],sensors,templates),sensors,D[tr],S[tr]),T[tr][:,targ])
    return aug,norm,templates
def stage(data,isphys,mat=None):
    X,T,g,D,S,F,bad=data
    out=[]; jrows={k:[] for k in TASKS}
    for fold in sorted(set(F)):
        tr=F!=fold
        test=np.flatnonzero(~tr)
        assert not set(g[tr])&set(g[test])
        c=[]; ev=[]
        for s in np.unique(g[test]):
            a=test[(g[test]==s)&~bad[test]]
            if len(a)<4: continue
            c.extend(a[:3]);ev.extend(a[3:])
        c=np.array(c);ev=np.array(ev)
        assert not set(c)&set(ev)
        for j,task in enumerate(TASKS):
            sensors=PRIMARY_TASKS[task]['sensors']
            names=PRIMARY_TASKS[task]['target_names']
            targ=tuple(range(2*j,2*j+2)) if isphys else PRIMARY_TASKS[task]['targets']
            aug,norm,templates=models_for(X,T,g,D,S,tr,targ,sensors,j,fold,isphys)
            xx=X[ev];gt=g[ev]; y=T[ev][:,targ];cf=X[c];cg=g[c]
            frames={(int(sid),s):functional_frame(cf[cg==sid,s]) for sid in np.unique(gt) for s in sensors}
            def pred(x, model=aug): return model.predict(engineered_features(x,sensors,D[ev],S[ev])).astype(float)
            p0=pred(xx)
            if not isphys:
                slopes=[]
                for k in range(6):
                    v=np.eye(6)[k].reshape(2,3)*STEP
                    slopes.append((pred(rot(xx,v,frames,gt,sensors))-pred(rot(xx,-v,frames,gt,sensors)))/(2*STEP))
                jac=np.stack(slopes,axis=2)
                for sid in np.unique(gt):
                    a=jac[gt==sid]
                    jrows[task].append(np.einsum('ntj,ntk->tjk',a,a)/len(a))
            else:
                for angle,ax,pair,sign,z in cases():
                    xa=rot(xx,z,frames,gt,sensors)
                    pa=pred(xa)
                    xn=reg(xa,rot(cf,z,frames,cg,sensors),gt,cg,sensors,templates)
                    pn=pred(xn,norm)
                    ps=pred(reg(xa,cf,gt,cg,sensors,templates),norm)
                    for it,t in enumerate(names):
                        slope=np.sqrt(max(0,z.ravel()@mat[task][it]@z.ravel()))
                        for sid in np.unique(gt):
                            ii=gt==sid
                            out.append(dict(fold=fold,subject=int(sid),pair=pair,target=t,task=task,angle=angle,axis=ax,sign=sign,
                                            n=len(y[ii]),score=slope,shift=np.mean((pa[ii,it]-p0[ii,it])**2),
                                            keep=np.mean((pa[ii,it]-y[ii,it])**2),fresh=np.mean((pn[ii,it]-y[ii,it])**2),stale=np.mean((ps[ii,it]-y[ii,it])**2)))
        print("Camargo" if isphys else "virtual",fold,"calibration records",len(c),"score records",len(ev),flush=True)
    return pd.DataFrame(out) if isphys else {k:np.mean(v,axis=0) for k,v in jrows.items()},jrows
def summarize(x):
    keys=['task','target','angle','axis','sign','pair']
    q=x.groupby(keys,as_index=False).agg(score=('score','first'),observed_shift=('shift','mean'))
    q.observed_shift=np.sqrt(q.observed_shift)
    correlations=[]
    for (t,a),v in q[q.angle.gt(0)].groupby(['target','angle']):
        correlations.append(dict(target=t,angle=a,spearman=spearmanr(v.score,v.observed_shift).statistic,
                                 mae_deg=np.mean(abs(v.score-v.observed_shift)),observed_max=v.observed_shift.max(),predicted_max=v.score.max()))
    q.to_csv(args.out/'condition_transfer.csv',index=False)
    pd.DataFrame(correlations).to_csv(args.out/'ranking.csv',index=False)
    # Match the calibration budget at each imposed angle and sensor configuration.
    # Select top 2 of 6 signed axis states using only virtual-cohort response scores.
    kk=['task','angle','pair','axis','sign']
    case=q.groupby(kk,as_index=False).score.mean()
    case=case.sort_values(['task','angle','pair','score','axis','sign'],ascending=[True,True,True,False,True,True])
    case['gate']=(case.groupby(['task','angle','pair']).cumcount()<2)&case.angle.gt(0)
    x=x.merge(case[kk+['gate']],on=kk,validate='many_to_one')
    x['direction']=np.where(x.gate,x.fresh,x.keep)
    x['matched_budget']=np.where(x.angle.gt(0), x.keep+(x.fresh-x.keep)/3,x.keep)
    x['oracle']=np.minimum(x.keep,x.fresh)
    cols=['keep','fresh','direction','matched_budget','oracle']
    s=x[x.angle.gt(0)].groupby(['subject','target'])[cols].mean().pow(.5)
    # An oracle knows the answer; not a comparator for deployable claims.
    rng=np.random.default_rng(20261222)
    rows=[]
    for label,b in [('all_four',s.groupby(level=0).mean()),*[(t,s.xs(t,level='target')) for t in sorted(set(x.target))]]:
        n=len(b)
        ix=rng.integers(0,n,(5000,n))
        for m in cols:
            vals=b[m].to_numpy()
            delta=vals-b.keep.to_numpy()
            db=delta[ix].mean(axis=1)
            vs=(vals-b.matched_budget.to_numpy())[ix].mean(axis=1)
            rows.append(dict(target=label,policy=m,n=n,rmse=vals.mean(),delta_vs_keep=delta.mean(),lo=np.quantile(db,.025),hi=np.quantile(db,.975),
                             delta_vs_budget=(vals-b.matched_budget.to_numpy()).mean(),budget_lo=np.quantile(vs,.025),budget_hi=np.quantile(vs,.975)))
    pd.DataFrame(rows).to_csv(args.out/'policy.csv',index=False)
    case.to_csv(args.out/'policy_cases.csv',index=False)
    x['direction_from_stale']=np.where(x.gate,x.fresh,x.stale)
    x['budget_from_stale']=x.stale+(x.fresh-x.stale)/3
    variants=['stale','fresh','direction_from_stale','budget_from_stale']
    same=x[x.angle.gt(0)].groupby(['subject','target'])[variants].mean().pow(.5)
    ss=[]
    for label, b in [('all_four',same.groupby(level=0).mean()),*[(t,same.xs(t,level='target')) for t in sorted(set(x.target))]]:
        ix=rng.integers(0,len(b),(5000,len(b)))
        for m in variants:
            diff=(b[m]-b.stale).to_numpy()
            lo,hi=np.quantile(diff[ix].mean(axis=1),[.025,.975])
            ss.append(dict(target=label,policy=m,n=len(b),rmse=b[m].mean(),delta_vs_stale=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(ss).to_csv(args.out/'same_model_calibration.csv',index=False)
    assert np.max(np.abs(x.loc[x.angle.eq(0),'stale']-x.loc[x.angle.eq(0),'fresh']))<1e-9
    clean=x[x.angle.eq(0)].groupby(['subject','target'])[['keep','fresh']].mean().pow(.5)
    clean.groupby(level=1).mean().to_csv(args.out/'clean.csv')
if __name__=='__main__':
    args.out.mkdir(exist_ok=True)
    m,j=stage(load_virt(),False)
    np.savez(args.out/'virtual_small_rotation_map.npz',**m)
    print('map frozen before Camargo scoring',flush=True)
    x,_=stage(load_phys(),True,m)
    x.to_csv(args.out/'camargo_condition_subject.csv',index=False)
    summarize(x)
