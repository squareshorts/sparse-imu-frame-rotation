"""Main table: own / other-participant / virtual maps in three coordinate systems.
sensor: raw sensor axes (not comparable across cohorts, so no virtual map); functional: gravity + dominant gyroscope axis;
registered: each person's calibration signature aligned (proper Kabsch rotation) to the physical training-participant template."""
src=open('final_analysis.py').read().split("rows=[];per=[]")[0]; exec(src)
from strengthening.run_orientation_baselines_fold import _kabsch_row,_phase_signature,build_training_templates
def regframes(X,g,c,sen,tm): return {(int(s),q):_kabsch_row(_phase_signature(X[c][g[c]==s,q]),tm[q]).T for s in np.unique(g[c]) for q in sen}
rows=[];resid=[]
VX,VT,Vg,VD,VS,VF,Vb=V;X,T,g,D,S,F,bad=P
for kind in ('ridge','ridge0','net'):
    vj={}   # virtual jacobians in raw sensor axes: J_frame = J_sensor @ blockdiag(frame).T
    for fold in sorted(set(VF)):
        tr=VF!=fold;c,e=split(Vg,np.flatnonzero(~tr),Vb)
        for j,task in enumerate(TASKS):
            sen=PRIMARY_TASKS[task]['sensors'];m=fit(kind,VX,VT,Vg,VD,VS,tr,PRIMARY_TASKS[task]['targets'],sen,j,fold,False)
            I={(int(s),q):np.eye(3) for s in np.unique(Vg[c]) for q in sen}
            vj.setdefault(task,[]).append((c,e,jac(m,VX[e],I,Vg[e],sen,VD[e],VS[e])))
    for fold in sorted(set(F)):
        tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad);ct,_=split(g,np.flatnonzero(tr),bad)
        for j,task in enumerate(TASKS):
            sen=PRIMARY_TASKS[task]['sensors'];targ=tuple(range(2*j,2*j+2));m=fit(kind,X,T,g,D,S,tr,targ,sen,j,fold,True)
            tm=build_training_templates(X[tr],g[tr],sen)
            for fk in ('sensor','functional','registered'):
                mk={'sensor':lambda X_,g_,c_:{(int(s),q):np.eye(3) for s in np.unique(g_[c_]) for q in sen},
                    'functional':lambda X_,g_,c_:frames(X_,g_,c_,sen),'registered':lambda X_,g_,c_:regframes(X_,g_,c_,sen,tm)}[fk]
                fr=mk(X,g,c);frt=mk(X,g,ct)
                Jc=jac(m,X[c],fr,g[c],sen,D[c],S[c]);Je=jac(m,X[e],fr,g[e],sen,D[e],S[e]);Jt=jac(m,X[ct],frt,g[ct],sen,D[ct],S[ct])
                Gt=np.mean([gram(Jt[g[ct]==s]) for s in np.unique(g[ct])],0)
                Gv=None
                if fk!='sensor':
                    acc=[]
                    for vc,ve,Jv in vj[task]:
                        fv=mk(VX,Vg,vc)
                        for s in np.unique(Vg[ve]):
                            B=np.zeros((6,6));B[:3,:3]=fv[int(s),sen[0]];B[3:,3:]=fv[int(s),sen[1]]
                            acc.append(gram(Jv[Vg[ve]==s]@B.T))
                    Gv=np.mean(acc,0)
                    if fk=='registered' and kind=='ridge':
                        for vc,_,_ in vj[task]:
                            for s in np.unique(Vg[vc]):
                                for q in sen:
                                    A=_phase_signature(VX[vc][Vg[vc]==s,q]);resid.append(dict(cohort='virtual',sensor=q,r=np.corrcoef((A@_kabsch_row(A,tm[q])).ravel(),tm[q].ravel())[0,1]))
                        for s in np.unique(g[c]):
                            for q in sen:
                                A=_phase_signature(X[c][g[c]==s,q]);resid.append(dict(cohort='physical',sensor=q,r=np.corrcoef((A@_kabsch_row(A,tm[q])).ravel(),tm[q].ravel())[0,1]))
                p=lambda x:m.predict(engineered_features(x,sen,D[e],S[e])).astype(float)
                p0=p(X[e]);y=T[e][:,targ]
                for ang in (7.5,15.):
                    Z=(U*ang).reshape(-1,6);R=np.stack([p(rot(X[e],z.reshape(2,3),fr,g[e],sen)) for z in Z])
                    for s in np.unique(g[e]):
                        ii=g[e]==s;Jo=Jc[g[c]==s]
                        for it,t in enumerate(PRIMARY_TASKS[task]['target_names']):
                            o=np.sqrt(((R[:,ii,it]-p0[ii,it])**2).mean(1));e0=np.sqrt(((p0[ii,it]-y[ii,it])**2).mean())
                            inc=np.sqrt(((R[:,ii,it]-y[ii,it])**2).mean(1))-e0
                            mp=dict(own=gram(Jo)[it],own1=gram(Jo[:1])[it],group=Gt[it],ceiling=gram(Je[ii])[it])
                            if Gv is not None: mp['virtual']=Gv[it]
                            for k,M in mp.items():
                                v=score(M,Z);rows.append(dict(model=kind,frame=fk,angle=ang,target=t,subject=int(s),map=k,rho=spearmanr(v,o).statistic,rho_err=spearmanr(v,inc).statistic,mae=np.abs(v-o).mean(),slope=(v@o)/(v@v),shift=np.median(o),shift95=np.quantile(o,.95),e0=e0,inc=np.median(inc),inc95=np.quantile(inc,.95)))
r=pd.DataFrame(rows);r.to_csv(OUT/'coordinates_participants.csv',index=False)
b=np.random.default_rng(8);ix=b.integers(0,19,(5000,19));ci=lambda d:np.quantile(np.asarray(d)[ix].mean(1),[.025,.975])
out=[]
for k,z in r.groupby(['model','frame','angle','target']):
    w=z.pivot(index='subject',columns='map',values='rho');assert len(w)==19
    d=dict(zip(['model','frame','angle','target'],k))
    for mname in w: 
        l=ci(w[mname]);q=z[z['map']==mname];d.update({mname:w[mname].mean(),mname+'_lo':l[0],mname+'_hi':l[1],mname+'_mae':q.mae.mean(),mname+'_slope':q.slope.median(),mname+'_err':q.rho_err.mean()})
    for o_ in ('group','virtual','own1'):
        if o_ in w: q=w.own-w[o_];l=ci(q);d.update({'d_'+o_:q.mean(),'d_'+o_+'_lo':l[0],'d_'+o_+'_hi':l[1],'n_'+o_:(q>0).sum()})
    q=z[z['map']=='own'];d.update({c_:q[c_].mean() for c_ in ('shift','shift95','e0','inc','inc95')});d['own_min']=w.own.min();out.append(d)
o=pd.DataFrame(out);o.to_csv(OUT/'coordinates_summary.csv',index=False)
pd.set_option('display.width',250,'display.max_columns',60)
a=o[o.angle==15]
print(a[['model','frame','target','own','own_lo','own_hi','own1','group','group_lo','group_hi','virtual','virtual_lo','virtual_hi','ceiling','d_group','d_group_lo','d_group_hi','n_group','d_virtual','d_virtual_lo','d_virtual_hi']].round(2).to_string(index=False))
print(a[['model','frame','target','own_mae','group_mae','virtual_mae','own_slope','group_slope','virtual_slope','own_err','group_err','shift','shift95','e0','inc','inc95','own_min']].round(2).to_string(index=False))
print(o[(o.angle==7.5)][['model','frame','target','own','group','virtual','d_group','d_group_lo','d_group_hi']].round(2).to_string(index=False))
print(pd.DataFrame(resid).groupby(['cohort','sensor']).r.describe().round(2))
