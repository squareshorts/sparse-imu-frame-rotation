"""Final analyses for the short communication. Run beside run.py and camargo_external.npz.
All maps are computed before the 15-degree response of the evaluation strides is scored."""
import sys; sys.argv=['x','--repo','..']
import warnings; warnings.filterwarnings('ignore')
from run import *
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
OUT=Path('final'); OUT.mkdir(exist_ok=True)
NAMES=[t for k in TASKS for t in PRIMARY_TASKS[k]['target_names']]
rng=np.random.default_rng(1)
U=rng.normal(size=(300,2,3)); U/=np.linalg.norm(U,axis=2,keepdims=True)
class Net:   # fixed a priori: one hidden layer, 64 tanh units, 5-seed ensemble
    def fit(s,F,Y):
        s.a=StandardScaler().fit(F);s.b=StandardScaler().fit(Y)
        s.m=[MLPRegressor(hidden_layer_sizes=(64,),activation='tanh',alpha=1.,learning_rate_init=1e-3,max_iter=150,random_state=k).fit(s.a.transform(F),s.b.transform(Y)) for k in range(5)]
        return s
    def predict(s,F): return s.b.inverse_transform(np.mean([m.predict(s.a.transform(F)) for m in s.m],0))
def fit(kind,X,T,g,D,S,tr,targ,sensors,j,fold,isphys):
    if kind=='ridge0':
        F=engineered_features(X[tr],sensors,D[tr],S[tr]);return WeightedRidge(100).fit(F,T[tr][:,targ],np.ones(len(F)))
    seed=(20260907+int(fold)*2000000+1000000+j if not isphys else 20260907+int(fold)*100000+len(TASKS[j])*1000+100)
    x,y,_,d,s=make_augmented_training_set(X[tr],T[tr][:,targ],g[tr],D[tr],S[tr],sensors,10.,5,seed)
    F=engineered_features(x,sensors,d,s)
    return WeightedRidge(100).fit(F,y,np.full(len(F),1/6)) if kind=='ridge' else Net().fit(F,y)
def jac(m,x,fr,g,sen,D,S):
    f=lambda q:m.predict(engineered_features(q,sen,D,S)).astype(float);J=[]
    for k in range(6):
        v=np.eye(6)[k].reshape(2,3)*2.5
        J.append((f(rot(x,v,fr,g,sen))-f(rot(x,-v,fr,g,sen)))/5.)
    return np.stack(J,2)
gram=lambda J:np.einsum('ntj,ntk->tjk',J,J)/len(J)
def split(g,idx,bad):
    c=[];e=[]
    for s in np.unique(g[idx]):
        a=idx[(g[idx]==s)&~bad[idx]]
        if len(a)<4: continue
        c.extend(a[:3]);e.extend(a[3:])
    return np.array(c),np.array(e)
frames=lambda X,g,c,sen:{(int(s),q):functional_frame(X[c][g[c]==s,q]) for s in np.unique(g[c]) for q in sen}
score=lambda M,Z:np.sqrt(np.maximum(0,np.einsum('ka,ab,kb->k',Z,M,Z)))
V=load_virt();P=load_phys()
print('rms accel/gyro thigh virtual',np.sqrt((V[0][:,1,:,:3]**2).sum(-1).mean()),np.sqrt((V[0][:,1,:,3:]**2).sum(-1).mean()),'physical',np.sqrt((P[0][:,1,:,:3]**2).sum(-1).mean()),np.sqrt((P[0][:,1,:,3:]**2).sum(-1).mean()))
rows=[];per=[];clean=[];store={}
for kind in ('ridge','ridge0','net'):
    vmaps={t:[] for t in NAMES};vclean=[]
    X,T,g,D,S,F,bad=V
    for fold in sorted(set(F)):
        tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad)
        for j,task in enumerate(TASKS):
            sen=PRIMARY_TASKS[task]['sensors'];targ=PRIMARY_TASKS[task]['targets']
            m=fit(kind,X,T,g,D,S,tr,targ,sen,j,fold,False);fr=frames(X,g,c,sen)
            J=jac(m,X[e],fr,g[e],sen,D[e],S[e])
            for s in np.unique(g[e]):
                G=gram(J[g[e]==s])
                for it,t in enumerate(PRIMARY_TASKS[task]['target_names']): vmaps[t].append(G[it])
    vm={t:np.mean(v,0) for t,v in vmaps.items()}
    X,T,g,D,S,F,bad=P
    for fold in sorted(set(F)):
        tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad);ct,_=split(g,np.flatnonzero(tr),bad)
        assert not set(g[tr])&set(g[e])
        for j,task in enumerate(TASKS):
            sen=PRIMARY_TASKS[task]['sensors'];targ=tuple(range(2*j,2*j+2));names=PRIMARY_TASKS[task]['target_names']
            m=fit(kind,X,T,g,D,S,tr,targ,sen,j,fold,True)
            fr=frames(X,g,c,sen);frt=frames(X,g,ct,sen)
            f=lambda x:m.predict(engineered_features(x,sen,D[e],S[e])).astype(float)
            Jc=jac(m,X[c],fr,g[c],sen,D[c],S[c]);Jt=jac(m,X[ct],frt,g[ct],sen,D[ct],S[ct])
            Gt=np.mean([gram(Jt[g[ct]==s]) for s in np.unique(g[ct])],0)     # training participants, same model
            Gh={s:gram(Jc[g[c]==s]) for s in np.unique(g[c])}
            p0=f(X[e]);y=T[e][:,targ]
            for ang in (7.5,15.):
                Z=(U*ang).reshape(-1,6)
                R=np.stack([f(rot(X[e],z.reshape(2,3),fr,g[e],sen)) for z in Z])
                for s in np.unique(g[e]):
                    ii=g[e]==s
                    Jo=Jc[g[c]==s]
                    oth=np.mean([Gh[q] for q in Gh if q!=s],0)            # held-out others, same model
                    for it,t in enumerate(names):
                        o=np.sqrt(((R[:,ii,it]-p0[ii,it])**2).mean(1))
                        rm=np.sqrt(((R[:,ii,it]-y[ii,it])**2).mean(1));inc=rm-np.sqrt(((p0[ii,it]-y[ii,it])**2).mean())
                        maps=dict(own3=gram(Jo)[it],own2=gram(Jo[:2])[it],own1=gram(Jo[:1])[it],train=Gt[it],heldout_others=oth[it],virtual=vm[t])
                        sc={k:score(M,Z) for k,M in maps.items()}
                        sc['geometry']=np.abs(Z[:,0]-Z[:,3])
                        for k,v in sc.items():
                            top=set(np.argsort(v)[-30:])&set(np.argsort(o)[-30:])
                            rows.append(dict(model=kind,angle=ang,target=t,subject=int(s),map=k,rho=spearmanr(v,o).statistic,rho_error=spearmanr(v,inc).statistic,
                                mae=np.nan if k=='geometry' else np.abs(v-o).mean(),slope=np.nan if k=='geometry' else (v@o)/(v@v),top30=len(top)/30))
                        if kind=='ridge' and ang==15: store[(t,int(s))]=np.stack([sc['own3'],sc['train'],sc['virtual'],o])
                        per.append(dict(model=kind,angle=ang,target=t,subject=int(s),shift_med=np.median(o),shift_max=o.max(),rmse0=np.sqrt(((p0[ii,it]-y[ii,it])**2).mean()),inc_med=np.median(inc),n_eval=int(ii.sum())))
    print(kind,'done',flush=True)
R=pd.DataFrame(rows);R.to_csv(OUT/'participant_map_results.csv',index=False)
Q=pd.DataFrame(per);Q.to_csv(OUT/'participant_response.csv',index=False)
np.savez_compressed(OUT/'scatter_ridge15.npz',**{f'{t}|{s}':v for (t,s),v in store.items()})
b=np.random.default_rng(7);ix=b.integers(0,19,(5000,19));ci=lambda d:np.quantile(d[ix].mean(1),[.025,.975])
su=[];dd=[]
for (k,a,t),d in R.groupby(['model','angle','target']):
    W=d.pivot(index='subject',columns='map',values='rho');assert W.shape[0]==19
    for m in W: 
        l=ci(W[m].to_numpy());z=d[d['map']==m];su.append(dict(model=k,angle=a,target=t,map=m,mean=W[m].mean(),lo=l[0],hi=l[1],median=W[m].median(),min=W[m].min(),rho_error=z.rho_error.mean(),mae=z.mae.mean(),slope_med=z.slope.median(),slope_min=z.slope.min(),slope_max=z.slope.max(),top30=z.top30.mean()))
    for m in ('train','heldout_others','virtual','geometry','own1'):
        q=(W.own3-W[m]).to_numpy();l=ci(q);dd.append(dict(model=k,angle=a,target=t,contrast='own3-'+m,mean=q.mean(),lo=l[0],hi=l[1],n_better=int((q>0).sum())))
su=pd.DataFrame(su);dd=pd.DataFrame(dd);su.to_csv(OUT/'summary.csv',index=False);dd.to_csv(OUT/'contrasts.csv',index=False)
pd.set_option('display.width',220,'display.max_rows',500)
print(su[su.angle==15].drop(columns='angle').round(2).to_string(index=False));print(dd[dd.angle==15].round(2).to_string(index=False))
print(su[(su.angle==7.5)&su['map'].isin(['own3','train','virtual'])].round(2).to_string(index=False))
print(Q.groupby(['model','angle','target'])[['shift_med','shift_max','rmse0','inc_med']].mean().round(2));print(Q[(Q.model=='ridge')&(Q.angle==15)&(Q.target==NAMES[0])].n_eval.describe())
