"""Independent numerical checks for the saved synthetic demonstrations."""
from pathlib import Path
import csv, math
from collections import Counter
import numpy as np
from scipy.integrate import quad
from scipy.special import beta, digamma, expit
P=Path(__file__).resolve().parent/'results'
def rows(name):
    with open(P/name, newline='') as f: return list(csv.DictReader(f))
def entropy(x):
    return -sum(v*math.log(v) for v in [x,1-x] if v>0)
for a in [1,2,4,6,10,15,30]:
    integ=quad(lambda p: entropy(p)*p**(a-1)*(1-p)**(a-1)/beta(a,a),0,1,epsabs=1e-11)[0]
    assert abs(math.log(2)-integ-(math.log(2)+digamma(a+1)-digamma(2*a+1)))<1e-9
for r in np.linspace(0,1,101):
    # Direct joint probabilities of current and future states. Observation reveals current state.
    prior=np.array([.3,.7]); transition=r*np.eye(2)+(1-r)*np.tile(prior,(2,1)); joint=prior[:,None]*transition
    assert abs(joint.max(axis=1).sum()-.7-.3*max(0,1.4*r-.4))<1e-12
for a in [1,10]:
    for c in [.5,.7]:
        post=[a/(2*a+1),(a+1)/(2*a+1)]
        value=sum(max(c,p) for p in post)/2-max(c,.5)
        assert abs(value-(1/(4*(2*a+1)) if c==.5 else 0))<1e-12
rec=rows('model_recovery.csv'); totals=Counter()
for row in rec: totals[row['domain'],row['generator']]+=int(row['count'])
assert len(totals)==8 and set(totals.values())=={60}
d=rows('synthetic_choices.csv'); assert len(d)==61920
assert sum(int(x['n_choices']) for x in d)==6192000
assert all(0<=int(x['choose_A_count'])<=int(x['n_choices']) for x in d)
assert all(max(abs(float(x[k])) for k in ['information_gain_difference','variance_reduction_difference','VOI_difference'])<1e-12 for x in d if x['full_feedback']=='1.0')
assert len(rows('synthetic_forecasts.csv'))==10400
print('PASS: beta-Bernoulli quadrature, route continuation enumeration, consumer VOI, recovery counts, simulated data dimensions, full-feedback contrasts.')
