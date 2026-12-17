"""Create the manuscript artwork as editable vector PDF and SVG at 165 mm."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from design import K,T,g,L,base
out=base/'artwork'
out.mkdir(exist_ok=True)
ink='#152D41'; muted='#425564'; grey='#D8E0E5'; teal='#006B60'; blue='#1B5994'; ochre='#A54210'; light='#D7ECE6'; dark='#673B70'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'mathtext.fontset':'dejavusans','axes.labelcolor':ink,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'fee','axes.labelsize':8.4,'text.color':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#8B9CA7','axes.linewidth':.6,'lines.solid_capstyle':'round',
    'xtick.major.size':2.5,'ytick.major.size':0,'xtick.major.width':.6,'ytick.major.pad':4,'xtick.major.pad':4,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,
    'legend.handlelength':1.6,'legend.columnspacing':1.6,'legend.handletextpad':.45,'legend.fontsize':7.8,'legend.frameon':False})
def heading(fig,x,letter,title):
    fig.text(x,.94,letter,color=ink,weight='bold',size=10.6,va='center')
    fig.text(x+.038,.94,title,weight='bold',size=9.3,va='center')
def save(fig,stem):
    fig.savefig(out/(stem+'.pdf'),metadata=dict(CreationDate=None,Title=stem,Creator='Matplotlib'))
    fig.savefig(out/(stem+'.svg'),metadata=dict(Date=None))
    plt.close(fig)
def fees():
    fig=plt.figure(figsize=(165/25.4,2.74))
    axes=[fig.add_axes([x,.184,.405,.652]) for x in [.084,.578]]
    heading(fig,.015,'A','Changing the walking payoff')
    heading(fig,.523,'B','Allowing for unknown scale')
    n=g(.25)/L; lo=g(.5)/L
    for ax in axes:
        ax.set_ylim(-.008,.532)
        ax.set_yticks(np.arange(0,.51,.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.grid(axis='y',color=grey,lw=.53)
        ax.axhspan(lo,.5,color=light,zorder=1)
        for y in [lo,.5]:ax.axhline(y,color=teal,lw=.72,zorder=2)
        ax.axhline(n,color=blue,lw=1.25,ls=(0,(4,2)))
    ax,ax2=axes
    ax.set_ylabel('Normalised fee',labelpad=3)
    ax.set_xlim(.5,.8)
    ax.set_xticks([.50,.55,.60,.65,.70,.75,.80])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xlabel(r'Walking payoff  $r$',labelpad=4)
    x=np.linspace(.5,.8,601)
    ax.plot(x,[T(.5,r,0) for r in x],color=ochre,lw=1.6,zorder=4)
    ax.plot(x,[T(.5,r,.1) for r in x],color=ochre,lw=1.2,ls=(0,(2.4,1.6)),zorder=4)
    ax.text(.789,.45,'Regime',ha='right',va='center',color=teal,weight='bold')
    ax.text(.51,.158,'Forecast',ha='left',va='center',color=blue,weight='bold')
    ax.text(.508,.062,'Acting',color=ochre,weight='bold',va='center')
    for i,(yy,s,lab) in enumerate([(.108,'-',r'$\tau=0$'),(.025,(0,(2.4,1.6)),r'$\tau=0.10$')]):
        ax.plot([.572,.595],[yy,yy],color=ochre,lw=1.35,ls=s)
        ax.text(.601,yy,lab,va='center',color=ochre)
    ax2.set_xlim(0,.30)
    ax2.set_xticks(np.arange(0,.301,.05),['0','.05','.10','.15','.20','.25','.30'])
    ax2.set_xlabel(r'Future logit scale  $\tau$',labelpad=4)
    xx=np.linspace(0,.30,601)
    bot=np.r_[.25,T(.5,2/3,xx[1:])]
    top=np.r_[1/3,T(.5,5/8,xx[1:])]
    assert np.all(top+1e-12>=bot)
    ax2.fill_between(xx,bot,top,color='#F6D3BB',lw=0)
    ax2.plot(xx,bot,color=ochre,lw=1.18)
    ax2.plot(xx,top,color=ochre,lw=1.18)
    ax2.text(.15,.45,'Regime   0.399–0.500',ha='center',va='center',color=teal,weight='bold')
    ax2.text(.284,.163,'Forecast   0.189',ha='right',va='top',color=blue,weight='bold')
    ax2.annotate('Acting',xy=(.11,.292),xytext=(.155,.346),ha='left',va='center',color=ochre,weight='bold',arrowprops=dict(arrowstyle='-',color=ochre,lw=.75))
    ax2.text(.15,.049,r'$5/8\ \leq\ r\ \leq\ 2/3$',ha='center',color=muted,fontsize=8.5)
    save(fig,'Fig1_fees')
def data():
    fig=plt.figure(figsize=(165/25.4,2.76))
    heading(fig,.013,'A','Prediction by choice number')
    heading(fig,.522,'B','Response to prior sampling')
    ax=fig.add_axes([.091,.19,.383,.555])
    ax2=fig.add_axes([.661,.19,.321,.555])
    df=pd.read_csv(base/'choices/trial_uncertainty.csv')
    df=df[df.baseline.eq('M') & df.trial.isin(list(map(str,range(1,11))))]
    ax.grid(axis='y',color=grey,lw=.55)
    ax.axhline(0,color='#8797A1',lw=.8)
    ax.set_ylim(-.062,.434)
    ax.set_xlim(.42,10.58)
    ax.set_xticks(np.arange(1,11))
    ax.set_yticks([0,.1,.2,.3,.4],['0','0.1','0.2','0.3','0.4'])
    ax.set_ylabel('Log loss reduction (nats)',labelpad=4)
    ax.set_xlabel('Choice in game',labelpad=4)
    def series(axis,x,y,e,c,m,label,vertical=True):
        return axis.errorbar(x,y,**({'yerr':e} if vertical else {'xerr':e}),fmt=m,ms=4.4 if vertical else 5.0,
            markeredgewidth=.6,mfc=c if m=='o' else 'white',mec=c,ecolor=c,elinewidth=1.0,capsize=1.8,
            color=c,label=label,clip_on=False)
    for i,(s,c,m,label) in enumerate([('M+I',blue,'o','Information'),('M+U',ochre,'s','Untried')]):
        d=df[df.extension.eq(s)]
        series(ax,d.trial.astype(int)+.28*(i-.5),d.gain,1.96*d.refit_se,c,m,label)
    ax.legend(loc='center',bbox_to_anchor=(.475,1.122),ncol=2)
    ax.text(4,.271,'Choice 2',color=ink,weight='bold',va='center')
    ax.text(4,.178,'714 switches\nin 880 games',color=muted,va='center',linespacing=1.3,bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
    df=pd.read_csv(base/'horizon/results/coefficients.csv')
    studies=['Mizell','Wang','Zajkowski']
    ax2.set_xlim(-1.0,.36)
    ax2.set_ylim(-.61,2.64)
    ax2.grid(axis='x',color=grey,lw=.55)
    ax2.axvline(0,color='#738694',lw=.88)
    ax2.set_yticks([2,1,0],['Mizell et al.','Wang &\nWilson','Zajkowski\net al.'])
    ax2.tick_params(axis='y',pad=6)
    ax2.set_xticks([-.9,-.6,-.3,0,.3],['−0.9','−0.6','−0.3','0','0.3'])
    ax2.set_xlabel(r'Less sampled side coefficient  $u_H$',labelpad=4)
    for i,(par,c,m,label) in enumerate([('H1_L',dark,'o','One choice'),('H6_L',teal,'s','Six choices')]):
        d=df[df.model.eq('flex')&df.parameter.eq(par)].set_index('study').loc[studies]
        series(ax2,d.estimate,np.array([2,1,0])+.26*(.5-i),1.96*d.jack_se,c,m,label,False)
    ax2.legend(loc='center',bbox_to_anchor=(.315,1.122),ncol=2,columnspacing=1)
    save(fig,'Fig2_choices')
if __name__=='__main__':fees();data()
