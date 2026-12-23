import pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.lines import Line2D
W=pathlib.Path('final')
r=pd.read_csv(W/'coordinates_participants.csv');s=pd.read_csv(W/'coordinates_summary.csv')
T=['knee_stance_flex_deg','knee_swing_flex_deg','ankle_dorsiflex_deg','ankle_plantarflex_deg'];L=['Knee\n0–50%','Knee\n55–100%','Ankle\nDorsi-\nflexion','Ankle\nPlantar-\nflexion']
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'legend.frameon':False})
fig,(a,b)=plt.subplots(1,2,figsize=(7.6,4.15),gridspec_kw=dict(width_ratios=[1,1],left=.115,right=.985,bottom=.19,top=.79,wspace=.36))
C={'own':'#B5461C','group':'#33638D','virtual':'#6B6B6B'};M={'own':'o','group':'s','virtual':'^'};N={'own':"Individual windows",'group':"Other participants",'virtual':'Virtual IMUs'}
p=r[(r.model=='ridge')&(r.frame=='registered')&(r.angle==15)];q=s[(s.model=='ridge')&(s.frame=='registered')&(s.angle==15)].set_index('target')
for i,t in enumerate(T):
    for k,m in enumerate(C):
        x=i+(k-1)*.27;v=np.sort(p[(p.target==t)&(p['map']==m)].rho);assert len(v)==19
        a.scatter(x-.05+np.tile([-.035,0,.035],7)[:19],v,s=7,color=C[m],alpha=.4,lw=0,marker=M[m])
        a.errorbar(x+.065,q.loc[t,m],yerr=[[q.loc[t,m]-q.loc[t,m+'_lo']],[q.loc[t,m+'_hi']-q.loc[t,m]]],fmt=M[m],ms=5,color=C[m],capsize=2,lw=1.2)
a.axhline(0,c='.75',lw=.8,zorder=0);a.set(xticks=range(4),ylim=(-.35,1.05),xlim=(-.5,3.5),ylabel='Prediction-shift rank correlation\n(Spearman)');a.set_xticklabels(L,fontsize=8,linespacing=1.05); a.tick_params(axis='x',pad=5)
a.legend(frameon=False,handles=[Line2D([],[],marker=M[m],color=C[m],ls='',ms=5,label=N[m]) for m in C],loc='lower left',bbox_to_anchor=(-.02,1.0),ncols=1,labelspacing=.25,handletextpad=.1,columnspacing=.8)
mc={'ridge':('#B5461C','o','Ridge, augmented'),'ridge0':('#33638D','s','Ridge, no augmentation'),'net':('#3F7F5F','D','Neural network')}
for i,t in enumerate(T):
    j=0
    for mod in mc:
        for fr in ('registered','sensor'):
            z=s[(s.model==mod)&(s.frame==fr)&(s.angle==15)&(s.target==t)].iloc[0];x=i-.31+j*.124;j+=1
            b.errorbar(x,z.d_group,yerr=[[z.d_group-z.d_group_lo],[z.d_group_hi-z.d_group]],fmt=mc[mod][1],ms=4,color=mc[mod][0],mfc=mc[mod][0] if fr=='registered' else 'white',capsize=1.5,lw=1)
b.axhline(0,c='.6',lw=.8,ls='--',zorder=0);b.set(xticks=range(4),ylim=(-.1,.55),xlim=(-.5,3.5),ylabel='Individual − group\n(rank correlation)');b.set_xticklabels(L,fontsize=8,linespacing=1.05); b.tick_params(axis='x',pad=5)
h=[Line2D([],[],marker=v[1],color=v[0],ls='',ms=4,label=v[2]) for v in mc.values()]+[Line2D([],[],marker='o',color='.2',ls='',ms=4,label='Registered axes'),Line2D([],[],marker='o',color='.2',mfc='white',ls='',ms=4,label='Sensor axes')]
b.legend(frameon=False,handles=h,loc='lower left',bbox_to_anchor=(-.02,1.0),ncols=2,labelspacing=.25,handletextpad=.1,columnspacing=.7)
a.text(-.13,1.08,'a',transform=a.transAxes,fontweight='bold'); b.text(-.13,1.08,'b',transform=b.transAxes,fontweight='bold')
fig.canvas.draw()
for ax in (a,b):
    bb=[label.get_window_extent() for label in ax.get_xticklabels()]
    assert all(bb[i].x1+3 < bb[i+1].x0 for i in range(len(bb)-1)), 'overlapping category labels'
    assert not ax.get_legend().get_frame_on()
fig.savefig('figure1.pdf');fig.savefig('figure1.png',dpi=200)
nm={'ridge':'Ridge, augmented','ridge0':'Ridge, unaugmented','net':'Neural network'};fn={'registered':'Registered','sensor':'Sensor','functional':'Functional'};tn=dict(zip(T,['Knee, early cycle','Knee, late cycle','Dorsiflexion','Plantarflexion']))
f=lambda v:'--' if pd.isna(v) else f'${v:.2f}$'
ci=lambda z,k:'--' if k not in z or pd.isna(z[k]) else f"${z[k]:.2f}$ (${z[k+'_lo']:.2f}$, ${z[k+'_hi']:.2f}$)"
def tab(ang,name):
    o=[]
    for m in nm:
        for g_ in fn:
            for i,t in enumerate(T):
                z=s[(s.model==m)&(s.frame==g_)&(s.angle==ang)&(s.target==t)].iloc[0]
                o.append(' & '.join([nm[m] if i==0 and g_=='registered' else '',fn[g_] if i==0 else '',tn[t],ci(z,'own'),ci(z,'group'),ci(z,'virtual'),ci(z,'d_group'),f(z.own1),f(z.ceiling)])+r' \\')
            o.append(r'\addlinespace[2pt]')
        o.append(r'\midrule')
    open(name,'w').write('\n'.join(o[:-1]))
tab(15.,'tabS1.tex');tab(7.5,'tabS2.tex')
o=[]
for m in nm:
    for i,t in enumerate(T):
        z=s[(s.model==m)&(s.frame=='registered')&(s.angle==15)&(s.target==t)].iloc[0]
        o.append(' & '.join([nm[m] if i==0 else '',tn[t]]+[f(z[k]) for k in ('shift','shift95','own_mae','virtual_mae','own_slope','virtual_slope','e0','inc','inc95','own_err')])+r' \\')
    o.append(r'\midrule')
open('tabS3.tex','w').write('\n'.join(o[:-1]))
