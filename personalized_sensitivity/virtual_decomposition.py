"""Deployed (physical-cohort) model differentiated on virtual strides: separates model from signal source. Registered axes."""
src=open('final_analysis.py').read().split("rows=[];per=[]")[0]; exec(src)
from strengthening.run_orientation_baselines_fold import _kabsch_row,_phase_signature,build_training_templates
VX,VT,Vg,VD,VS,VF,Vb=V;X,T,g,D,S,F,bad=P
VX=VX.copy();VX[...,:3]/=9.80665;VS=np.zeros_like(VS)      # g units; speed constant as in physical cohort
vc,ve=split(Vg,np.arange(len(Vg)),Vb);rows=[]
rf=lambda X,g,c,sen,tm:{(int(s),q):_kabsch_row(_phase_signature(X[c][g[c]==s,q]),tm[q]).T for s in np.unique(g[c]) for q in sen}
for kind in ('ridge','ridge0','net'):
  for fold in sorted(set(F)):
    tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad)
    for j,task in enumerate(TASKS):
        sen=PRIMARY_TASKS[task]['sensors'];m=fit(kind,X,T,g,D,S,tr,tuple(range(2*j,2*j+2)),sen,j,fold,True);tm=build_training_templates(X[tr],g[tr],sen)
        fr=rf(X,g,c,sen,tm);fv=rf(VX,Vg,vc,sen,tm)
        Jv=jac(m,VX[ve],fv,Vg[ve],sen,VD[ve],VS[ve]);Gv=np.mean([gram(Jv[Vg[ve]==s]) for s in np.unique(Vg[ve])],0)
        p=lambda x:m.predict(engineered_features(x,sen,D[e],S[e])).astype(float);p0=p(X[e]);Z=(U*15).reshape(-1,6)
        R=np.stack([p(rot(X[e],z.reshape(2,3),fr,g[e],sen)) for z in Z])
        for s in np.unique(g[e]):
            for it,t in enumerate(PRIMARY_TASKS[task]['target_names']):
                o=np.sqrt(((R[:,g[e]==s,it]-p0[g[e]==s,it])**2).mean(1));v=score(Gv[it],Z)
                rows.append(dict(model=kind,target=t,subject=int(s),rho=spearmanr(v,o).statistic,slope=(v@o)/(v@v)))
r=pd.DataFrame(rows);r.to_csv(OUT/'virtual_strides_deployed_model.csv',index=False)
ix=np.random.default_rng(8).integers(0,19,(5000,19))
q=r.groupby(['model','target']).apply(lambda z:pd.Series(dict(rho=z.rho.mean(),lo=np.quantile(z.rho.to_numpy()[ix].mean(1),.025),hi=np.quantile(z.rho.to_numpy()[ix].mean(1),.975),slope=z.slope.median())))
q.to_csv(OUT/'virtual_strides_deployed_model_summary.csv');print(q.round(2))
