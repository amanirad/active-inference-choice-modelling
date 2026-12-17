"""Additional fee-design figure. Run after reproduce.py."""
import csv
from math import log, log1p, expm1, exp
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from reproduce import bands, OUT
# The regular and bold IBM Plex Sans TTFs are open fonts. DejaVu is a fallback.
font = 'IBM Plex Sans' if any(f.name == 'IBM Plex Sans' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcdefaults()
mpl.rcParams.update({'font.family':font,'font.size':8.5,'font.weight':'normal',
                     'mathtext.fontset':'stixsans','axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.56,
                     'axes.edgecolor':'#63737D','xtick.major.width':.56,
                     'ytick.major.size':0,'ytick.major.pad':4,'xtick.major.pad':3,
                     'xtick.major.size':2.4,'xtick.labelsize':7.9,'ytick.labelsize':7.9,
                     'xtick.color':'#334753','ytick.color':'#334753','pdf.fonttype':42,
                     'pdf.compression':9,'path.simplify':False,'svg.hashsalt':'bus-fees'})
with (OUT/'crossings.csv').open() as f:
    tau_equal=next(float(z['tau']) for z in csv.DictReader(f)
                   if float(z['v'])==.36 and float(z['r'])==.75)
with (OUT/'scale_curves.csv').open() as f: rows=list(csv.DictReader(f))

# Display t / (t + 0.20) while labelling ticks in the original units.
def xp(t):
    return t/(t+.20)
def K(t,v,r):
    # Log-space form of equation (10) is stable even very close to 0.
    a=v/(4*t)
    b=abs(1-2*r)/(4*t)
    u=2*((a-b) + log(-expm1(-2*a)) - log1p(exp(-2*b)))
    return .5*(max(u,0)+log1p(exp(-abs(u))))
def T(t,v,r):
    return K(t,v,r)/K(t,1,r) if t else bands(v,r)[3]
navy = '#182D3A'
green, mint, pale = '#07584C','#469786','#D4EDE6'
blue, coral = '#2357A0','#B43B07'
fig=plt.figure(figsize=(160/25.4,57.75/25.4),dpi=150)
panels=[(.36,.75,'T075','A','Fees can coincide',r'$v = 0.36,\; r = 0.75$'),
        (.50,2/3,'T_tuned','B','Fees are distinct',r'$v = 1/2,\; r = 2/3$')]
for i,(v,r,col,letter,title,pars) in enumerate(panels):
    ax=fig.add_axes([.086+i*.468,.190,.429,.675])
    ax.set_axisbelow(True)
    ax.set_xlim(0,1)
    ax.set_ylim(0,.505)
    ticks=[0,.05,.10,.20,.5,1]
    ax.set_xticks([xp(t) for t in ticks]+[1],['0','0.05','0.10','0.20','0.50','1',r'$\infty$'])
    ax.set_yticks([j/10 for j in range(6)],['0','0.1','0.2','0.3','0.4','0.5'])
    ax.tick_params(labelleft=not i)
    for y in (.1,.2,.3,.4,.5):
        if (not i and y==.1) or (i and y==.2): continue
        ax.axhline(y,zorder=0,lw=.45,color='#D8E0E4')
    ax.text(-.003,1.082,letter,transform=ax.transAxes,va='baseline',ha='left',size=10.2,weight='bold',color=navy)
    ax.text(.066,1.082,title,transform=ax.transAxes,va='baseline',ha='left',size=9.25,weight='bold',color=navy)
    ax.text(.997,1.082,pars,transform=ax.transAxes,va='baseline',ha='right',size=9.3,color=navy)
    lo,hi,nxt,det=bands(v,r)
    ax.axhspan(lo,hi,facecolor=pale,edgecolor='none',zorder=1)
    for val in (lo,hi): ax.axhline(val,lw=.65,color=mint,zorder=1.4)
    ax.text(.5,(lo+hi)/2,f'Service regime   {lo:.3f}–{hi:.3f}',ha='center',va='center',size=8.3,color=green,weight='bold')
    ax.axhline(nxt,color=blue,lw=1.18,ls=(0,(4,2.15)),zorder=2)
    ax.text(.978,nxt-.018,f'Forecast   {nxt:.3f}',ha='right',va='top',size=8.25,weight='bold',color=blue)
    t0=tau_equal if not i else .1
    y0=T(t0,v,r)
    assert abs(y0-(nxt if not i else .286))<(.0005 if i else 1e-10)
    for row in rows:
        assert abs(T(float(row['tau']),v,r)-float(row[col]))<1.e-12
    # Use both the archived grid and a dense grid on the displayed axis.
    x=sorted({j/1400 for j in range(1401)}|{xp(t0)}|{xp(float(row['tau'])) for row in rows})
    y=[T(.2*z/(1-z),v,r) if z<1 else v**2 for z in x]
    assert abs(y[-1]-T(1e5,v,r)) < 1.e-9
    if i:
        assert all(.25-1.e-12<=q<1/3 for q in y)
    ax.plot(x,y,color=coral,lw=1.55,zorder=4,solid_capstyle='butt')
    ax.plot(0,det,'o',mec=coral,mfc='white',mew=1.12,ms=4.0,zorder=7,clip_on=False)
    ax.text(.978,.157 if not i else .274,'Gain from acting',weight='bold',ha='right',va='bottom',color=coral,size=8.25,bbox={'facecolor':'white','edgecolor':'none','pad':.7})
    ax.plot(xp(t0),y0,marker='o',mfc=navy,mec='white',mew=.60,ms=5,zorder=6)
    ax.annotate(rf'$\tau\,\approx\,{t0:.3f}$' if not i else rf'$T={y0:.3f}$',(xp(t0),y0),(.176 if not i else .224,.213 if not i else .348),xycoords='data',ha='center',va='center',color=navy,fontsize=9.2,bbox={'facecolor':'white','edgecolor':'none','pad':.7},arrowprops={'arrowstyle':'-','shrinkA':1.4,'shrinkB':3.,'color':navy,'lw':.67})
fig.text(.018,.524,'Normalised fee, $T$',ha='center',va='center',rotation='vertical',color=navy,size=8.9)
fig.text(.534,.047,'Future logit scale, $\\tau$',ha='center',va='center',color=navy,size=8.9)
fig.savefig(OUT/'fees.pdf',metadata={'Title':'Normalised indifference fees across future logit scales','CreationDate':None,'ModDate':None})
fig.savefig(OUT/'fees.svg',metadata={'Date':None,'Title':'Normalised indifference fees across future logit scales'})
fig.savefig(OUT/'fees.png',dpi=600)
plt.close(fig)
