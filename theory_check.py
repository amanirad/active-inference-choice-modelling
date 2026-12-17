"""Independent numerical checks of the final article's analytic examples.
A grid check is a diagnostic, not a substitute for the proofs in S1--S2.
Requires mpmath. No empirical choice data are used.
"""
import mpmath as mp
mp.mp.dps=80
L=mp.log(2)
def h(p):
    if p==0 or p==1:return mp.mpf(0)
    return -p*mp.log(p)-(1-p)*mp.log(1-p)
def g(z):return L-h((1+mp.sqrt(z))/2)
def K(v,r,t):
    x=1/(4*t)
    return mp.log1p(mp.sinh(v*x)**2/mp.cosh((1-2*r)*x)**2)/2
def T(v,r,t):return K(v,r,t)/K(1,r,t)
v=mp.mpf('.5'); n=g(v*v)/L; lo=g(v)/L
assert n<mp.mpf('.25')<mp.mpf(1)/3<lo<v
mn=1; mx=0
for j in range(31):
    r=mp.mpf(5)/8+j*(mp.mpf(2)/3-mp.mpf(5)/8)/30
    for i in range(201):
        t=mp.power(10,-3+mp.mpf(i)*5/200)
        z=T(v,r,t)
        assert mp.mpf(1)/4<z<mp.mpf(1)/3,(r,t,z)
        mn=min(mn,z);mx=max(mx,z)
print('6231 positive-scale checks passed:',float(mn),float(mx))
m=mp.mpf('.30'); w=mp.mpf('.375'); a=(v-w)/(1-v); b=w/v
ell4=(v/b)*g(b)/L; hi4=1-(1-v)*(L-g(a))/(1-a)/L
print('Three pure motives:',float(n),float(lo),float(v))
print('Locked-menu regime-share bounds:',float((m-n)/(v-n)),float((m-n)/(lo-n)))
print('Four-moment bounds:',float(ell4),float(hi4))
print('Four-moment regime-share bounds:',float((m-n)/(hi4-n)),float((m-n)/(ell4-n)))
print('Numerical crossing for v=.5 r=.7:',mp.findroot(lambda t:T(v,mp.mpf('.7'),t)-n,(mp.mpf('.03'),mp.mpf('.04'))))
v2=mp.mpf('.36'); n2=g(v2*v2)/L
print('Open-menu lower share in old deterministic design:',float((mp.mpf('.20')-n2)/(v2-n2)))
print('Trial-2 logit regressor magnitude:',float(mp.log(mp.mpf(11)/(1+mp.mpf(100)/110))/2))
# Affine expected future utilities and logsum identity.
soft=lambda z: mp.log(1+mp.exp(z))
r=mp.mpf(2)/3;t=mp.mpf('.1')
for v in [mp.mpf('.5'),mp.mpf(1)]:
    ps=[(1-v)/2,(1+v)/2]; p=[1/(1+mp.exp(-(x-r)/t)) for x in ps]
    p0=1/(1+mp.exp(-(mp.mpf('.5')-r)/t))
    gm=mp.sqrt(p[0]*p[1])/(mp.sqrt(p[0]*p[1])+mp.sqrt((1-p[0])*(1-p[1])))
    kl=sum(p0*mp.log(p0/x)+(1-p0)*mp.log((1-p0)/(1-x)) for x in p)/2
    assert abs(gm-p0)<mp.mpf('1e-70') and abs(kl-K(v,r,t))<mp.mpf('1e-70')
    print('v=',v,'conditional probabilities:',float(p[0]),float(p[1]),'prior:',float(p0),'K:',float(kl))
print('All independent numerical checks passed.')
