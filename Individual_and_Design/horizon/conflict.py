"""Additional Horizon summaries for the three pre-existing leave-ID-out comparisons.

Place beside study.py. Run after study.py with python conflict.py --raw raw
The paired change is estimated over IDs observed at both horizons.
The change SE equals the paired SD divided by the square root of this count.
The fraction uses the total change in held-out log loss, which can be small.
All contrasts condition on observed stimuli and are exploratory.
"""
from study import np, pd, Path, argparse, obtain, prepare, first_features, lopo, loss
def run(name,raw):
    d=obtain(name,raw,False)
    if name=='Wang': d=d[d.age>=18]
    c,r,s,h,*_=prepare(d)
    f=first_features(c,r,h)
    sel=f['L']!=0
    conflict=f['L']==f['R']
    # Conflict and aligned subsets share the same estimation sample.
    y=f['y'][sel]
    nll=lambda k: loss(y,lopo(f[k][sel],y,s[sel])[0])
    delta=nll('B')-nll('G')
    out=[]
    for k,ii in [('conflict',conflict),('aligned',sel&~conflict)]:
        a=pd.DataFrame(dict(s=s,h=h,p=(2*f['y']-1==f['L']).astype(float)))[ii]
        pb=a.groupby(['s','h']).p.mean().unstack().dropna()
        diff=(pb[1]-pb[0])*100
        out.append(dict(study=name,group=k,usable=len(diff),change_pp=diff.mean(),paired_se_pp=diff.sem(),
                        greater=(diff>0).sum(),same=(diff==0).sum(),lower=(diff<0).sum(),
                        n=int(ii.sum()),gain=delta[ii[sel]].mean(),
                        total_gain_fraction=delta[ii[sel]].sum()/delta.sum()))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in ['Mizell','Wang','Zajkowski']:
        rows.extend(run(name,args.raw))
    pd.DataFrame(rows).to_csv(args.out/'conflict.csv',index=False)
