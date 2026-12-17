"""Calculate the fee examples and published-summary results. Python 3.9 or later."""
from math import comb, exp, fsum, isclose, log, log1p, sqrt, sinh, cosh
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
LN2 = log(2)


def save(name, fields, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(fields.split())
        wr.writerows(rows)

def read_inputs(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def h(p):
    return 0.0 if p in (0, 1) else -p*log(p)-(1-p)*log1p(-p)

def g(v):
    return LN2-h((1+sqrt(v))/2)

def sigmoid(z):
    return 1/(1+exp(-z)) if z >= 0 else exp(z)/(1+exp(z))

def voi(v,r):
    return max(v-abs(2*r-1),0)/4

def bands(v,r):
    return g(v)/LN2, v, g(v*v)/LN2, voi(v,r)/voi(1,r)

def design():
    matched = sigmoid(2*h(.7))
    assert round(matched,3) == .772
    opposite = sigmoid(-2*h(.7))
    assert round(opposite,3)==.228 and isclose(opposite+matched,1.)
    print('Attainable endpoints for matched marginal beliefs at beta=2',opposite,matched)
    # Figure 1B. The non-regime terms contribute at most 1/3 to the
    # normalised fee, and the regime term can contribute at most 1/2.
    other_max = 1/3
    regime_max = bands(.5,2/3)[1]
    share = (.40-other_max)/(regime_max-other_max)
    assert isclose(share,.40)
    print('Lower bound on the regime contribution at T=.40 (panel B)',share)
    vals = [j/200 for j in range(201)]
    rows = [(v,*bands(v,.75),bands(v,.5)[-1]) for v in vals]
    save("fees.csv","v state_min state_max next_outcome instrumental_075 instrumental_050",rows)
    for v,lo,hi,nxt,_,base in rows:
        assert nxt <= lo+1e-12 and lo <= hi+1e-12 and isclose(base,v)
        for r in [.2,.5,.75,.9]:
            direct = .5*(max(r,(1+v)/2)+max(r,(1-v)/2))-max(r,.5)
            assert isclose(voi(v,r),direct,abs_tol=1e-12)
    v=.36
    assert isclose(g(v),LN2-h(.8))
    print('v=.36, r=.75. Scaled state limits, next outcome, economic value',bands(v,.75))
    print('v=.36 in nats followed by V(.5)', g(v),v*LN2,g(v*v),voi(v,.5))
    assert isclose(voi(.5,2/3)/voi(1,2/3),.25)
    print('Choice at fee .22, beta=2, unit weights', [sigmoid(2*(z-.22)) for z in (0,g(v),v*LN2)])

def mass(mix,n):
    return [comb(n,k)*fsum(w*q**k*(1-q)**(n-k) for q,w in mix) for k in range(n+1)]

def validation():
    v=.36
    models={'M1':[(.5,1)],'M2':[(.2,.5),(.8,.5)],'M3':[(0,.18),(.5,.64),(1,.18)]}
    for n in [1,2,3]:
        assert all(isclose(x,y) for x,y in zip(mass(models['M2'],n),mass(models['M3'],n)))
    test={name:mass(m,4) for name,m in models.items()}
    summary=[]
    for name,m in models.items():
        x=fsum(w*(2*q-1)**2 for q,w in m)
        w4=fsum(w*(2*q-1)**4 for q,w in m)
        info=LN2-fsum(w*h(q) for q,w in m)
        assert isclose(x,0 if name=='M1' else v)
        assert isclose(info,{'M1':0,'M2':g(v),'M3':v*LN2}[name],abs_tol=1e-12)
        assert info <= x/2+(LN2-.5)*w4+1e-12
        assert isclose(test[name][0]+test[name][4],(1+6*x+w4)/8)
        assert isclose(sum(test[name]),1)
        summary.append((name,x,w4,info,test[name][0]+test[name][4],sigmoid(2*(info-.22))))
    save('regimes.csv','model v w information p_all_alike p_buy_fee_022',summary)
    save("count_forecasts.csv","model k0 k1 k2 k3 k4",[(name,*probs) for name,probs in test.items()])
    losses=[]
    for tr in ['M2','M3']:
        for m,prob in test.items():
            value=fsum(-x*log(y) for x,y in zip(test[tr],prob))
            losses.append((tr,m,value))
    save('validation.csv','generator model exact_expected_loss', losses)
    scored={(gen,model):score for gen,model,score in losses}
    assert [scored[gen,'M2']-scored[gen,'M3']>.01 for gen in ('M2','M3')] == [False,True]
    print("Exact population losses",losses)

def dot(x,b):
    return fsum(t*u for t,u in zip(x,b))

def solve(A,b):
    # Partial-pivot elimination for at most four columns.
    m = [list(row)+[s] for row,s in zip(A,b)]
    n=len(b)
    for i in range(n):
        k=max(range(i,n),key=lambda j:abs(m[j][i]))
        m[i],m[k]=m[k],m[i]
        piv=m[i][i]
        if abs(piv)<1e-12:
            raise ValueError('Design is singular')
        m[i]=[s/piv for s in m[i]]
        for j in range(n):
            if j!=i:
                a=m[j][i]
                m[j]=[s-a*t for s,t in zip(m[j],m[i])]
    return [row[-1] for row in m]

def loss(row,b):
    x,y,n=row
    z=dot(x,b)
    return n*(max(z,0)+log1p(exp(-abs(z))))-y*z

def fit(rows):
    # Aggregate log-score optimum. No iid-based inference on repeated people.
    d=len(rows[0][0])
    b=[0.0]*d
    for _ in range(80):
        pred=[(x,y,n,sigmoid(dot(x,b))) for x,y,n in rows]
        grad=[fsum(x[j]*(y-n*p) for x,y,n,p in pred) for j in range(d)]
        if max(map(abs,grad))<1e-8:
            return b
        H=[[fsum(n*p*(1-p)*x[j]*x[k] for x,y,n,p in pred) for k in range(d)] for j in range(d)]
        b=[s+t for s,t in zip(b,solve(H,grad))]
    raise ArithmeticError('Scoring iteration failed to converge')

def transport():
    data=[{k:float(v) for k,v in row.items()} for row in read_inputs('transport.csv')]
    assert sum(a['bought_R'] for a in data)==78 and sum(a['offered'] for a in data)==300
    bymodel,byround=[],[]
    for form in ['price','net','separate']:
        for trend in [False,True]:
            rows=[]
            name=form+('_trend' if trend else '')
            for row in data:
                c,V=row['price_R'],row['value_R']
                x=[1]+{'price':[-c],'net':[V-c],'separate':[-c,V]}[form]
                if trend:
                    x.append(row['round'])
                rows.append((x,row['bought_R'],row['offered']))
            b=fit(rows)
            predicted=[sigmoid(dot(x,b)) for x,_,_ in rows]
            total=sum(n for _,_,n in rows)
            insample=fsum(loss(row,b) for row in rows)/total
            excluded=0
            for j,row in enumerate(rows):
                bh=fit(rows[:j]+rows[j+1:])
                excluded+=loss(row,bh)
                byround.append((name,j+1,row[1]/row[2],predicted[j],sigmoid(dot(row[0],bh)),loss(row,bh)/row[2]))
            bymodel.append((name,b[0],b[1],0 if form=='price' else (b[1] if form=='net' else b[2]),
                            b[-1] if trend else 0,predicted[1],predicted[9],insample,excluded/total))
            print(*bymodel[-1])
    errs={model:[rr[-1] for rr in byround if rr[0]==model] for model in ('price_trend','separate_trend')}
    improvements=[p-s for p,s in zip(errs['price_trend'],errs['separate_trend'])]
    wins=sum(x>0 for x in improvements)
    # All ten rounds offer the same number of purchase opportunities.
    assert all(a['offered']==30 for a in data)
    mean_improvement=fsum(improvements)/len(improvements)
    assert wins==4 and round(mean_improvement,4)==.0008
    print('Separate slopes vs price, both with trend: rounds improved, mean loss reduction',wins,mean_improvement)
    save('transport_models.csv','model intercept minus_price_coef value_coef round_coef fit2 fit10 fit_loss omitted_round_loss',bymodel)
    save('transport_predictions.csv','model round observed fitted omitted_round_prediction omitted_round_loss',byround)

def cues():
    stats={a['quantity']:float(a['value']) for a in read_inputs('psychology.csv')}
    p=stats['free_share']
    intercept=log(p/(1-p))
    gamma=intercept/LN2
    costly=stats['three_cent_share']
    lp3=log(costly/(1-costly))
    b=(intercept-lp3)/3
    def fitted(a,b): return sigmoid((2*log(a/(1-a))+log(b/(1-b)))/3)
    # Both predictions are monotone in the relevant reported shares.
    bounds=[]
    for end,delta in [('lower',-.005),('upper',.005)]:
        x,y=p+delta,costly+delta
        bounds.append((end,x,y,fitted(x,y),sigmoid(log(y/(1-y))/3)))
    save('cue_rounding.csv','bound free_share three_cent_share information_or_display_constant symmetric_price_only',bounds)
    print('One-cent rounding bounds',bounds)
    print('Cue coefficients (constant, per nat, per cent)',intercept,gamma,-b)
    prices=[(c,sigmoid(lp3*c/3),sigmoid(intercept-b*c)) for c in (0,1,3)]
    print('At one cent (price only, common slope with free premium)',*prices[1][1:])
    assert round(prices[1][1],3)==.381 and round(prices[1][2],3)==.513
    save("cue_prices.csv","cents symmetric_price_only information_or_display_constant",prices)
    rows=[]
    for r in [.5,.75,1]:
        info=LN2-h(r)
        rows.append((r,info,.5,sigmoid(gamma*info),sigmoid(intercept),sigmoid(intercept*(2*r-1))))
        print('Cue',*rows[-1])
    assert isclose(rows[-1][3],p)
    save("cue_predictions.csv","accuracy nats payoff_only information fixed_label linear_accuracy",rows)

def gamble():
    """Supplement S3.2. Independent groups in Ziano et al. (2021), Table 1."""
    cells={row['condition']:(int(row['accepted']),int(row['total']))
           for row in read_inputs('gamble.csv')}
    assert set(cells)=={'win','loss','unknown'}
    assert all(0<yes<n for yes,n in cells.values())
    odds={k:log(yes/(n-yes)) for k,(yes,n) in cells.items()}
    variances={k:1/yes+1/(n-yes) for k,(yes,n) in cells.items()}
    weights={'unknown':1.0,'win':-.5,'loss':-.5}
    contrast=fsum(weights[k]*odds[k] for k in weights)
    se=sqrt(fsum(weights[k]**2*variances[k] for k in weights))
    lower,upper=contrast-1.96*se,contrast+1.96*se
    observed=cells['unknown'][0]/cells['unknown'][1]
    prediction=sigmoid(.5*(odds['win']+odds['loss']))
    a,b=cells['win']
    c,d=cells['loss']
    assert isclose(prediction,sqrt(a*c)/(sqrt(a*c)+sqrt((b-a)*(d-c))))
    values=(prediction,observed,contrast,se,lower,upper)
    assert tuple(round(z,3) for z in values)==(.344,.436,.390,.206,-.013,.793)
    save('gamble_contrast.csv','predicted_unknown observed_unknown log_odds_contrast se lower_95 upper_95',[values])
    print('Second gamble: predicted and observed shares, contrast, SE, 95% limits',*values)

def heterogeneity():
    """S2.4. Compare scaled gains within types with a bound from pooled shares."""
    types=[(.9,.1),(.1,.9)]
    rows=[]
    for name,(p,q) in zip(('type_1','type_2'),types):
        accept=sqrt(p*q)
        reject=sqrt((1-p)*(1-q))
        prior=accept/(accept+reject)
        gain=-log(accept+reject)
        assert isclose(prior,.5) and isclose(gain,-log(.6))
        rows.append((name,p,q,prior,gain))
    p,q,p0=[.5*(rows[0][j]+rows[1][j]) for j in (1,2,3)]
    def kl(t): return p0*log(p0/t)+(1-p0)*log((1-p0)/(1-t))
    pooled=.5*(kl(p)+kl(q))
    assert isclose(pooled,0,abs_tol=1.e-14)
    rows.append(('pooled_bound',p,q,p0,pooled))
    save('heterogeneity.csv','sample pi_first pi_second pi_0 scaled_gain_or_bound',rows)
    print('Type-average scaled gain, pooled lower bound',.5*(rows[0][-1]+rows[1][-1]),pooled)


def sumlog(z):
    return max(0,z)+log1p(exp(-abs(z)))

def Vscaled(v,r,tau):
    x=.25/tau
    return .5*log1p((sinh(v*x)/cosh((r-.5)/(2*tau)))**2)

def T(v,r,tau):
    if not tau:
        return voi(v,r)/voi(1,r)
    return Vscaled(v,r,tau)/Vscaled(1,r,tau)

def future(signals,r,tau,scale=1):
    # Logit surplus differences use a first payoff scale of one by default.
    prior=fsum(p*m for p,m in signals)
    def adv(p): return scale*(p-r)/tau
    p0=sigmoid(adv(prior))
    cond=[sigmoid(adv(p)) for p,m in signals]
    def avg(xs): return fsum(x*t[1] for x,t in zip(xs,signals))
    g1=exp(avg([log(p) for p in cond]))
    g2=exp(avg([log1p(-p) for p in cond]))
    assert isclose(g1/(g1+g2),p0,abs_tol=1e-10)
    kl=avg([p0*log(p0/q)+(1-p0)*log((1-p0)/(1-q)) for q in cond])
    idx=avg([sumlog(adv(p)) for p,m in signals])-sumlog(adv(prior))
    assert isclose(idx,-log(g1+g2),abs_tol=1e-10)
    assert isclose(idx,kl,abs_tol=1e-10)
    return p0,*cond,idx

def crossing(v,r,a,b):
    """Find one crossing with next-outcome information in a specified bracket."""
    nxt=g(v*v)/LN2
    assert T(v,r,a)<nxt<T(v,r,b)
    for _ in range(70):
        z=(a+b)/2
        if T(v,r,z)>nxt: b=z
        else: a=z
    tau=(a+b)/2
    assert abs(T(v,r,tau)-nxt)<1e-12
    return (v,r,T(v,r,0),tau,T(v,r,tau),nxt)

def extra():
    v=.36
    crossings=[crossing(v,.75,.05,.1),crossing(.5,.70,.03,.04)]
    assert isclose(crossings[1][2],1/6)
    save('crossings.csv','v r deterministic tau logit_at_crossing next_outcome',crossings)
    print('Equal fee ratios for acting and forecasting',crossings)
    collision=crossings[0][3]
    vals=[]
    for tau in [collision,.1,.2]:
        for r in [.5,2/3,.75]:
            for u in [0,v,.5,1]:
                signs=[((1-u)/2,.5),((1+u)/2,.5)]
                row=future(signs,r,tau)
                assert abs(row[-1]-Vscaled(u,r,tau))<1e-10
                vals.append((u,r,tau,*row,T(u,r,tau)))
    save("continuation.csv","v r tau pi0 pi_minus pi_plus K T",vals)
    for i in range(1,101):
        u=i/200
        for t in [.005,.05,.1,.2,1,10]:
            assert T(u,.5,t)>=u*u-1e-12>g(u*u)/LN2-1e-12
            assert T(u,.75,t)<=4*u*u/3+1e-12<g(u)/LN2
    grid=[]
    for i in range(351):
        t=i/1000
        row=[t,T(v,.5,t),T(v,.75,t),T(.50,2/3,t)]
        assert .25-1e-12<=row[-1]<1/3
        grid.append(row)
    save('scale_curves.csv','tau T050 T075 T_tuned',grid)
    assert isclose(voi(.5,2/3),1/24) and isclose(voi(1,2/3),1/6)
    p0,minus,plus,k=future([(.25,.5),(.75,.5)],2/3,.1)
    print("At v=.50, r=2/3",bands(.5,2/3))
    print('Panel B at tau=.10: prior, conditional, arithmetic mean, both K values and T',
          p0,minus,plus,(minus+plus)/2,k,Vscaled(1,2/3,.1),T(.5,2/3,.1))
    for t in [.001,.05,.1,.2,1,10]:
        for u in [.36,.5,1]:
            for r in [.5,2/3,.75]:
                V=.5*sum(sumlog(((1+x*u)/2-r)/t) for x in [-1,1])-sumlog((.5-r)/t)
                assert isclose(V,Vscaled(u,r,t),abs_tol=1e-10)
    checks=[]
    for w in [v*v,.18,.25,v]:
        m=w/v
        l=(v-w)/(1-v)
        low=v*g(m)/m
        high=LN2-(1-v)*(LN2-g(l))/(1-l)
        for zvals,val in [([(0,1-v/m),(m,v/m)],low), ([(l,(1-v)/(1-l)),(1,(v-l)/(1-l))],high)]:
            assert abs(fsum(p*z for z,p in zvals)-v)<1e-12
            assert abs(fsum(p*z*z for z,p in zvals)-w)<1e-12
            assert abs(fsum(p*g(z) for z,p in zvals)-val)<1e-12
        checks.append((v,w,low,high,low/LN2,high/LN2))
    save('fourth_moment.csv','v w lower_nats upper_nats lower_fee upper_fee',checks)
    vals=[]
    for name,signals in [('A',[(.8,.5),(.2,.5)]),('B',[(.95,.25),(.35,.75)])]:
        info=LN2-fsum(m*h(p) for p,m in signals)
        for r in [.5,.8]:
            row=future(signals,r,1,12)
            vals.append((name,r,info,*row))
    save("reversal.csv","report threshold nats pi0 pi_high pi_low V",vals)
    return collision

def recovery(tau):
    # Each cell comprises n independent decisions of a homogeneous type.
    # Compare six simple hypotheses after fixing endpoint fees and price slope.
    v=.36
    labels=['next','variance','deterministic','logit','M2','M3']
    lo,hi,nxt,_=bands(v,.75)
    def fees(r):
        return [nxt,v*v,T(v,r,0),T(v,r,tau),lo,hi]
    allrows=[]
    for design,counts in [('single',(0,200)),('paired',(100,100))]:
        pred=[]; binpmf=[]; loglik=[]
        for n,r in zip(counts,[.5,.75]):
            p=[sigmoid(5*(t-.18)) for t in fees(r)]
            # Enforce the analytic equality at r=.75 before computing ties.
            if r==.75:
                assert abs(p[3]-p[0])<1e-12
                p[3]=p[0]
            pred.append(p)
            binpmf.append([[comb(n,k)*q**k*(1-q)**(n-k) for q in p] for k in range(n+1)])
            loglik.append([[k*log(q)+(n-k)*log1p(-q) for q in p] for k in range(n+1)])
        mat=[[0.]*6 for _ in labels]
        for k in range(counts[0]+1):
            for j in range(counts[1]+1):
                ll=[u+w for u,w in zip(loglik[0][k],loglik[1][j])]
                best=max(ll)
                ties=[i for i,l in enumerate(ll) if best-l<1.e-11]
                for gen in range(6):
                    prob=binpmf[0][k][gen]*binpmf[1][j][gen]
                    for cand in ties:
                        mat[gen][cand]+=prob/len(ties)
        for i,label in enumerate(labels):
            assert abs(sum(mat[i])-1)<1.e-12
            allrows.append((design,label,*mat[i]))
            print(design,label,*[round(x,4) for x in mat[i]])
    save('recovery.csv','design generator '+' '.join(labels),allrows)

if __name__=='__main__':
    design()
    validation()
    transport()
    cues()
    gamble()
    heterogeneity()
    recovery(extra())
    from ozone import ozone
    ozone()
