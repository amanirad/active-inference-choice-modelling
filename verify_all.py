#!/usr/bin/env python3
"""Validate archived bytes, final reported values, or regenerated CSVs.
The checks distinguish archived-output validation from a fresh fit.
"""
import argparse, csv, hashlib, subprocess, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
I=ROOT/'Individual_and_Design'; A=ROOT/'Aggregate_and_Theory'/'results'; S=ROOT/'Synthetic_Designs'/'results'

def integrity():
 for sub in ('Individual_and_Design',):
  base=ROOT/sub; lines=(base/'CSV_SHA256.txt').read_text().splitlines()
  for line in lines:
   sig,name=line.split('  ',1); assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sig, name
  print(f'{sub}: {len(lines)}/{len(lines)} CSV hashes match')
 for f in ROOT.rglob('*.py'): compile(f.read_bytes(),str(f),'exec')
 print('All Python scripts parse successfully')

def values(out):
 subprocess.run([sys.executable,'-B','verify.py'],cwd=I,check=True)
 records=[]
 def ck(name,actual,expected,dp=5):
  a=np.asarray(actual,dtype=float).ravel(); e=np.asarray(expected,dtype=float).ravel(); assert a.shape==e.shape, name
  ok=np.isclose(a,e,rtol=0,atol=.5005*10**(-dp));
  for j,(x,y,b) in enumerate(zip(a,e,ok)): records.append((name,j+1,repr(float(x)),repr(float(y)),dp,'PASS' if b else 'FAIL'))
 def read(f):return pd.read_csv(f)
 def ir(f):return read(I/f)
 def ar(f):return read(A/f)
 def sr(f):return read(S/f)
 # Main tables, figures and supplementary checks.
 c=ir('choices/bandit_scores.csv').query('q==10').set_index('model'); mods=['','+I','+winner','+S','+U']
 for row,m in enumerate('MABC'):ck('Main Table 1 '+m,[c.loc[m+x,'nll'] for x in mods],[[.39791,.39046,.39073,.38951,.37932],[.39845,.38842,.38864,.38734,.37667],[.37145,.37150,.37094,.37118,.36681],[.34119]*5][row])
 f=ir('fees.csv'); r=f[np.isclose(f.v,.5)&np.isclose(f.r,2/3)&np.isclose(f.tau,.1)].iloc[0]; ck('Section 4 worked fee',[r.next_arrival,r.regime_low,r.regime_high,r.action,r.p_prior,r.p_late,r.p_on_time,r.K],[.189,.399,.5,.286,.159,.015,.697,.432],3)
 r=ir('regimes.csv'); ck('Table S1 alike',r.alike,[.125,.53125,.5625]);ck('Table S1 M2 losses',r.loss_M2,[2.0848,1.5539,1.6106],4);ck('Table S1 M3 losses',r.loss_M3,[2.0901,1.6080,1.5473],4)
 r=ir('bifulco_means.csv');ck('Table S2 losses',r.mean_loss,[.9677,.9473,.9412],4);ck('Table S2 MAE',r.mae_pp,[8.63,6.83,6.41],2)
 r=ar('transport_models.csv').set_index('model').loc[['price','net','separate','price_trend','net_trend','separate_trend']];ck('Table S2a all columns',r[['fit2','fit10','omitted_round_loss']],[[.261,.261,.550],[.426,.158,.635],[.335,.203,.625],[.480,.060,.461],[.624,.043,.552],[.544,.045,.461]],3)
 ck('S3.1 trend sensitivity',r.loc[['price_trend','separate_trend'],'omitted_round_loss'],[.46138,.46058]); r=ir('denant_means.csv').set_index('terms');ck('S3.1 secondary-price sensitivity',r.loc[['price+round+highway','separate+round+highway'],'mean_loss'],[.47565,.48003])
 r=ir('choices/reward_forecasts.csv').query('prior==100 and variance==10 and subset=="all"');ck('S3.2 reward loss',r.mean_reward_loss,[2.52676]);r=ir('choices/fit_variances.csv').mean();ck('S3.2 fitted variance and loss',r[['prior_variance','variance','reward_loss','C','C+I']],[66.56036,1.09337,1.98213,.34277,.34277])
 r=ir('choices/rl.csv').groupby('model').nll.mean();ck('S3.3 RL means',sorted(r.tolist()),sorted([.38798,.36620,.34667]));r=ir('choices/q10/recovery_I_vs_S.csv').set_index('generator');ck('S3.3 recovery counts',[r.loc['M+I','I_wins'],r.loc['M+S','S_wins']],[560,593],0)
 r=ir('choices/personal_scores.csv').query('q==10 and tau==1').set_index('model');ck('S3.4 personal loss',r.loc[['C','C+I'],'nll'],[.30934,.30987]);r=ir('choices/personal_contrasts.csv').query('q==10 and tau==1 and left=="C" and right=="C+I"').iloc[0];ck('S3.4 personal counts',r[['better','tied','worse']],[17,17,10],0)
 r=ir('choices/scaled_bonus.csv');assert (r[['nll_gradient_low','nll_gradient_high']]>0).all().all(); ck('S3.4 gradient rows',len(r),270,0)
 r=ir('choices/terminal_inertia.csv').set_index('model');ck('Table S3',r.loc[['symmetric','inertia'],['terminal','immediate','blank','full','full_minus_blank','se_full_minus_blank']],[[.21377,.26622,.26622,.27662,.01040,.00371],[.18872,.24496,.25388,.25501,.00113,.00193]])
 r=ir('choices/transfer_details.csv').query('prior==100 and q==10').set_index('subset');ck('S4.1 transfer support',r.loc[['seen','unvisited'],'n'],[799,81],0);ck('S4.1 excess loss',r.loc[['seen','unvisited'],'mean_instrumental_minus_myopic'],[.00270,.08636]);r=ir('choices/dynamic_scores.csv').query('R==10 and fitted=="All"').set_index('trial');ck('S4.1 backward induction',r.loc[['1-10','3-10'],['mean_only','planning']],[[.39778,.37273],[.29894,.30542]])
 r=ir('choices/end_bootstrap.csv').query('q==10 and baseline=="B" and effect=="b9_minus_b10"').set_index('support');ck('S4.1 bootstrap',r.loc[['all','seen_by_9'],['signed','lower','upper']],[[7.30,-2.62,13.88],[2.81,-4.79,9.82]],2)
 studies=['Mizell','Wang','Zajkowski']; r=ir('horizon/results/horizon_sign_jackknife.csv');r=r[r.horizon.astype(str).isin(['1','6'])].copy();r['horizon']=r.horizon.astype(str);r=r.set_index(['study','horizon']);ck('Table S4 sign gains',r.loc[[(s,h) for s in studies for h in ['1','6']],['gain_signed','gain_nonnegative']],[[.02969,0],[-.00093,0],[.00594,0],[-.00017,-.00017],[.00185,0],[-.00177,-.00120]])
 r=ir('horizon/results/scale.csv').set_index('study');ck('S4.3 reward scale',r.loc[studies,['difference','se_difference']],[[6.10,1.25],[7.25,1.70],[2.95,1.41]],2)
 r=ar('cue_prices.csv').query('cents==1').iloc[0];ck('S5.1 lottery prices',r[['symmetric_price_only','information_or_display_constant']],[.381,.513],3);r=ar('cue_predictions.csv').query('accuracy==0.75').iloc[0];ck('S5.1 accuracy extrapolation',r[['information','fixed_label','linear_accuracy']],[.538,.690,.599],3)
 r=ar('gamble_contrast.csv').iloc[0];ck('S5.2 Ziano',r[['predicted_unknown','observed_unknown','log_odds_contrast','lower_95','upper_95']],[.344,.436,.390,-.013,.793],3)
 r=ar('ozone_summary.csv').set_index('bands');ck('Table S5 information',r[['I_wind','I_solar']],[[0,0],[.0691,.0363],[.0709,.0887]],4);r=ar('ozone_monthly.csv').query('report=="equal"').set_index('period');ck('Table S5 losses',r.loc['Both',['loss_1','loss_2','loss_3']],[.701,.639,.660],3);ck('S5.3 monthly changes',r.loc[['August','September'],'loss_3_minus_2'],[-.0064,.0425],4)
 r=ar('recovery.csv').set_index(['design','generator']); labels=['next','variance','deterministic','logit','M2','M3'];ck('Table S6 single diagonal',[100*r.loc[('single',x),x] for x in labels],[33.7,70.8,95.1,33.7,91.3,91.1],1);ck('Table S6 paired matrix',100*r.loc['paired',labels],[[71.9,23.3,0,4.8,0,0],[27.7,58.7,0,13.2,.4,0],[0,0,98.4,1.6,0,0],[3.5,11,1.7,83.1,.7,0],[0,.2,0,.6,90.8,8.3],[0,0,0,0,8.9,91.1]],1)
 # Additional reported values.
 r=ir('bifulco_means.csv');ck('Table S2 held-out advice columns',r[['mean_loss_1','mean_loss_2','mean_loss_3']],[[.8904,.9859,1.0269],[.8681,.9607,1.0131],[.8559,.9614,1.0062]],4);ck('Section 5.1 label information',r.MI,[0,.083,.138],3)
 r=ir('horizon/results/support.csv').set_index('study').loc[studies];ck('Main Table 2 support',r[['conflict','unequal']],[[1692,7231],[1501,6350],[1140,4800]],0);ck('S4.2 sample sizes',r[['IDs','games']],[[113,14461],[79,12712],[31,9600]],0)
 r=ir('horizon/results/conflict.csv').query('group=="conflict"').set_index('study').loc[studies];ck('Main Table 2 paired change',r[['change_pp','paired_se_pp']],[[12.1,3.2],[17.1,3.8],[5.1,3.1]],1);ck('S4.2 paired IDs',r.usable,[110,74,31],0)
 r=ir('horizon/results/first_lopo.csv').query('model in ["common","flex"]').pivot(index='study',columns='model',values='nll');ck('Main Table 2 predictive losses',r.loc[studies,['common','flex']],[[.55864,.55264],[.61503,.61190],[.59162,.59115]])
 r=ir('horizon/results/jackknife.csv').query('reference=="common"').set_index('study');ck('Main Table 2 reduction and SE',r.loc[studies,['gain','jackknife_se']],[[.00600,.00192],[.00313,.00148],[.00047,.00066]])
 r=ir('horizon/results/coefficients.csv').query('study=="Mizell" and model=="flex"').set_index('parameter');ck('Figure 2B Mizell coefficient',r.loc[['H1_L','H6_L'],'estimate'],[-.714,-.084],3)
 r=ir('horizon/results/horizon_sign_jackknife.csv');r=r[r.horizon.astype(str).isin(['1','6'])].copy();r['horizon']=r.horizon.astype(str);r=r.set_index(['study','horizon']);ck('Table S4 sign gain SE',r.loc[[(s,h) for s in studies for h in ['1','6']],['se_signed','se_nonnegative']],[[.00914,0],[.00110,0],[.00371,0],[.00165,.00165],[.00181,0],[.00094,.00202]])
 r=ar('cue_rounding.csv');ck('S5.1 rounded-price bounds',r[['information_or_display_constant','symmetric_price_only']],[[.506,.379],[.519,.384]],3)
 r=sr('parameter_recovery.csv');ck('Table S8 parameter recovery',r[['true','mean','rmse']],[[2,1.990,.110],[2,1.987,.078],[2,1.977,.116],[8,8.016,.457],[2,1.985,.098],[2,2.002,.079],[2,1.972,.079],[2,1.996,.086],[20,20.012,2.129],[2,1.997,.083]],3)
 # Complete synthetic tables as printed in S7-S9.
 gens=['EU','IG unit','Variance bonus','VOI unit']; fits=['EU','IG unit','IG free','Variance bonus','VOI unit','VOI free']
 exp_counts=[[[60,0,0,0,0,0],[0,60,0,0,0,0],[0,0,14,46,0,0],[0,0,1,0,59,0]],[[48,0,0,0,12,0],[0,60,0,0,0,0],[0,31,2,27,0,0],[11,0,0,0,49,0]]]
 exp_losses=[[[.66445,.67438,.66447,.66447,.66593,.66449],[.66550,.65599,.65604,.65637,.66132,.66001],[.66687,.64486,.64246,.64183,.65930,.65207],[.66439,.66930,.66367,.66365,.66320,.66321]],[[.66499,.66624,.66500,.66499,.66505,.66500],[.66463,.66362,.66365,.66380,.66442,.66424],[.66404,.66322,.66345,.66319,.66386,.66373],[.66500,.66600,.66503,.66501,.66497,.66498]]]
 for j,d in enumerate(['route','consumer']):
  r=sr('model_recovery.csv').query('domain==@d').pivot(index='generator',columns='selected_model',values='count');ck('Table S7 '+d+' counts',r.loc[gens,fits],exp_counts[j],0)
  r=sr('choice_logloss.csv').query('domain==@d').pivot(index='generator',columns='fitted_model',values='mean_test_logloss');ck('Table S7 '+d+' losses',r.loc[gens,fits],exp_losses[j])
 r=sr('state_validation.csv');ck('Table S9 parameters',r.parameters,[1,2,4],0);ck('Table S9 BIC',r.train_BIC,[501.27,347.78,359.63],2);ck('Table S9 scores',r[['test_logloss','ambiguity','information_gain','illustrative_choice_probability']],[[.61814,.61910,0,.5],[.39703,.41974,.19936,.59838],[.39709,.41958,.19952,.59846]])
 if out:
  with out.open('w',newline='') as f: w=csv.writer(f);w.writerow(['location','item','actual','reported','decimal_places','status']);w.writerows(records)
 failed=[r for r in records if r[-1]=='FAIL']; print(f'{len(records)-len(failed)}/{len(records)} scalar rounding checks passed (in addition to upstream verifier).')
 if failed: print(*failed,sep='\n');raise SystemExit(1)

def expected_outputs(mode):
 # All reference CSV files that should be generated from scratch in this mode.
 files=set()
 for p in (ROOT/'Aggregate_and_Theory'/'results').glob('*.csv'):files.add(p.relative_to(ROOT))
 for p in (ROOT/'Synthetic_Designs'/'results').glob('*.csv'):files.add(p.relative_to(ROOT))
 for p in I.glob('*.csv'):files.add(p.relative_to(ROOT))
 for name in ('mirror.csv','routes.csv','route_predictions.csv'):files.add((I/'choices'/name).relative_to(ROOT))
 if mode in ('choices','full'):
  for p in (I/'choices').rglob('*.csv'):files.add(p.relative_to(ROOT))
 if mode in ('horizon','full'):
  for p in (I/'horizon'/'results').glob('*.csv'):files.add(p.relative_to(ROOT))
 return files

def compare(work,out,mode):
 records=[]
 expected=expected_outputs(mode)
 for fam in ('Individual_and_Design','Aggregate_and_Theory','Synthetic_Designs'):
  for p in sorted((ROOT/fam).rglob('*.csv')):
   rel=p.relative_to(ROOT); q=work/rel; state='MISSING'; detail=''
   if q.exists():
    if p.read_bytes()==q.read_bytes(): state='BYTE_IDENTICAL'
    else:
     try:
      a,b=pd.read_csv(p),pd.read_csv(q); pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-8);state='NUMERICALLY_EQUIVALENT'
     except Exception as e: state='DIFFERENT';detail=str(e)[:300]
   scope='regenerated' if rel in expected else ('bundled input' if fam=='Aggregate_and_Theory' else 'archived participant output')
   records.append((str(rel),state,scope,detail))
 if out:
  with out.open('w',newline='') as f:w=csv.writer(f);w.writerow(['path','comparison','execution_scope','detail']);w.writerows(records)
 from collections import Counter
 print(dict(Counter(r[1] for r in records)));print('Execution scope:',dict(Counter(r[2] for r in records)))
 if any(r[1] in ('MISSING','DIFFERENT') for r in records): print('Differences need manual inspection; see CSV comparison.');raise SystemExit(1)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--integrity',action='store_true');p.add_argument('--values-only',action='store_true');p.add_argument('--compare',type=Path);p.add_argument('--output',type=Path);p.add_argument('--mode',choices=['offline','full','choices','horizon'],default='offline');a=p.parse_args()
 if a.compare:compare(a.compare.resolve(),a.output,a.mode)
 elif a.integrity:integrity()
 elif a.values_only:values(a.output)
 else:integrity();values(a.output)
