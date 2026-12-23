"""(1) Finite 15-degree rotations of the calibration strides vs the Jacobian map. (2) Virtual-trained models differentiated on each wearer's own physical calibration strides. Registered axes, 15 degrees."""
src=open('final_analysis.py').read().split("rows=[];per=[]")[0]; exec(src)
from strengthening.run_orientation_baselines_fold import _kabsch_row,_phase_signature,build_training_templates
VX,VT,Vg,VD,VS,VF,Vb=V;X,T,g,D,S,F,bad=P
XV=X.copy();XV[...,:3]*=9.80665;SV=np.full_like(S,np.mean(VS))   # units of the virtual cohort; speed at its mean
rf=lambda X,g,c,sen,tm:{(int(s),q):_kabsch_row(_phase_signature(X[c][g[c]==s,q]),tm[q]).T for s in np.unique(g[c]) for q in sen}
Z=(U*15).reshape(-1,6);rows=[]
for kind in ('ridge','ridge0','net'):
  vm={t:[fit(kind,VX,VT,Vg,VD,VS,VF!=k,PRIMARY_TASKS[t]['targets'],PRIMARY_TASKS[t]['sensors'],j,k,False) for k in sorted(set(VF))] for j,t in enumerate(TASKS)}
  for fold in sorted(set(F)):
    tr=F!=fold;c,e=split(g,np.flatnonzero(~tr),bad)
    for j,task in enumerate(TASKS):
        sen=PRIMARY_TASKS[task]['sensors'];m=fit(kind,X,T,g,D,S,tr,tuple(range(2*j,2*j+2)),sen,j,fold,True);tm=build_training_templates(X[tr],g[tr],sen);fr=rf(X,g,c,sen,tm)
        def resp(ix):
            p=lambda x:m.predict(engineered_features(x,sen,D[ix],S[ix])).astype(float);p0=p(X[ix])
            return np.stack([p(rot(X[ix],z.reshape(2,3),fr,g[ix],sen))-p0 for z in Z])
        Re=resp(e);Rc=resp(c);Jc=jac(m,X[c],fr,g[c],sen,D[c],S[c]);Je=jac(m,X[e],fr,g[e],sen,D[e],S[e])
        JV=[jac(q,XV[c],fr,g[c],sen,D[c],SV[c]) for q in vm[task]]
        for s in np.unique(g[e]):
            a=g[c]==s;b=g[e]==s
            for it,t in enumerate(PRIMARY_TASKS[task]['target_names']):
                o=np.sqrt((Re[:,b,it]**2).mean(1));lin=score(gram(Jc[a])[it],Z);fin=np.sqrt((Rc[:,a,it]**2).mean(1));v=score(np.mean([gram(q[a])[it] for q in JV],0),Z)
                rows.append(dict(model=kind,target=t,subject=int(s),jac=spearmanr(lin,o)[0],finite=spearmanr(fin,o)[0],lin_vs_finite_same_strides=spearmanr(lin,fin)[0],eval_map=spearmanr(score(gram(Je[b])[it],Z),o)[0],virtmodel_ownstrides=spearmanr(v,o)[0],vslope=(v@o)/(v@v),mae_jac=abs(lin-o).mean(),mae_fin=abs(fin-o).mean()))
r=pd.DataFrame(rows);r.to_csv(OUT/'revision_checks_participants.csv',index=False)
ix=np.random.default_rng(8).integers(0,19,(5000,19));r['d']=r.finite-r.jac
q=r.groupby(['model','target']).mean(numeric_only=True).drop(columns='subject');q['vslope_med']=r.groupby(['model','target']).vslope.median()
for k in ('d','virtmodel_ownstrides'):
    z=r.groupby(['model','target'])[k].apply(lambda y:np.quantile(y.to_numpy()[ix].mean(1),[.025,.975]).round(2));q[k+'_ci']=z.astype(str)
q.to_csv(OUT/'revision_checks_summary.csv');pd.set_option('display.width',250,'display.max_columns',30);print(q.round(2).to_string())
s=pd.read_csv(OUT/'coordinates_summary.csv');s=s[s.angle==15];s['excl']=s.d_group_lo>0;print(s.groupby('frame').excl.sum());print(s.groupby('model')[['own_err','group_err','virtual_err']].agg(['min','max']).round(2))
