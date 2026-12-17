"""Check reported values directly against the derived tables, with rounding tolerance."""
from pathlib import Path
import numpy as np
import pandas as pd
from design import g,L,T,K,bounds,weights
root=Path(__file__).resolve().parent
def read(file):return pd.read_csv(root/file)
def ck(x,y,dp=5):
    np.testing.assert_allclose(np.array(x,dtype=float),np.array(y,dtype=float),rtol=0,atol=.5005*10**(-dp))
s=read('choices/bandit_scores.csv').query('q==10').set_index('model')
models=['','+I','+winner','+S','+U']
reports=[[.39791,.39046,.39073,.38951,.37932],[.39845,.38842,.38864,.38734,.37667],[.37145,.37150,.37094,.37118,.36681],[.34119]*5]
for row,m in enumerate('MABC'):
    ck([s.loc[m+j,'nll'] for j in models],reports[row])
assert all(s.loc['C'+j,'folds_on_boundary']==44 for j in models[1:])
d=read('choices/trial_uncertainty.csv').set_index(['baseline','extension','trial']).sort_index()
for key,expected in zip([('M','M+I','all'),('M','M+I','2'),('M','M+I','3-10'),('M+I','M+U','all')],
                        [[.00745,.00546],[.17512,.05964],[-.01249,.00206],[.01114,.00306]]):
    ck(d.loc[key,['gain','refit_se']],expected)
assert d.loc[('M','M+I','all'),'improved']==35
ck(.5*np.log(11/(1+100/110)),.87563)
f=read('choices/fit_variances.csv').mean()
ck(f[['variance','prior_variance','C','C+I','reward_loss','trial9_myopic','trial9_planning']],[1.09337,66.56036,.34277,.34277,1.98213,.26725,.27311])
t=read('choices/terminal_inertia.csv').set_index('model')
ck(t.loc['symmetric',['terminal','immediate','full','full_minus_immediate','se_full_minus_immediate','derivative_at_zero']],[.21377,.26622,.27662,.01040,.00371,.00695])
ck(t.loc['inertia',['terminal','immediate','blank','full','full_minus_blank','se_full_minus_blank']],[.18872,.24496,.25388,.25501,.00113,.00193])
support=read('choices/end_support.csv').query('q==10 and trial==9 and fewest_earlier_choices==0')
ck(support.iloc[0][['n','fewer_chosen']],[81,2],0)
ck(read('choices/q10/recovery_I_vs_S.csv').set_index('generator').loc[['M+I','M+S'],'I_wins'],[560,407],0)
ck(read('bifulco_means.csv').mean_loss,[.9677,.9473,.9412],4)
ck(read('denant_means.csv').mean_loss.head(2),[.550,.635],3)
ck(read('denant_means.csv').iloc[:2][['p2','p10']],[[.261,.261],[.426,.158]],3)
H='horizon/results/'
studies=['Mizell','Wang','Zajkowski']
j=read(H+'jackknife.csv').query("reference=='common'").set_index('study').loc[studies]
ck(j.gain,[.006,.00313,.00047])
ck(j.jackknife_se,[.00192,.00148,.00066])
r=read(H+'first_lopo.csv').pivot(index='study',columns='model',values='nll').loc[studies]
ck(r['common'],[.55864,.61503,.59162])
ck(r.flex,[.55264,.61190,.59115])
c=read(H+'conflict.csv').query("group=='conflict'").set_index('study').loc[studies]
assert list(c.n)==[1692,1501,1140] and list(c.usable)==[110,74,31]
ck(c.change_pp,[12.1,17.1,5.1],1)
ck(c.paired_se_pp,[3.2,3.8,3.1],1)
q=read(H+'horizon_sign_jackknife.csv')
assert np.all(q.gain_nonnegative<=1e-10)
assert q[q.horizon=='both'].records.sum()==18381
assert np.all(q[q.horizon=='1'].negative==q[q.horizon=='1'].folds)
ck([g(.25)/L,g(.5)/L,T(.5,2/3,.1)],[.189,.399,.286],3)
ck(bounds(.5,.375),[.4303,.4591],4)
ck(np.array(weights(.3,.5))*100,[35.7,52.9],1)
ck(np.array(weights(.3,.5,.375))*100,[41.1,46.1],1)
for r in np.linspace(5/8,2/3,101):
    z=T(.5,r,np.geomspace(.0001,100,501))
    assert min(z)>.25-1e-9 and max(z)<1/3+1e-9
for stem in ('Fig1_fees','Fig2_choices'):
    for suffix in ('.pdf','.svg'): assert (root/'artwork'/(stem+suffix)).stat().st_size>5000
print('Theory, both manuscript tables, both figure sources, transport and transfer checks passed.')
