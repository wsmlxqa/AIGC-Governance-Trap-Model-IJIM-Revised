import numpy as np
from scipy.integrate import solve_ivp
BASE=dict(Cp2=80.,Rp2=30.,Em=80.,Eu=200.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.3,fp=65.,Eu0=650.)
p=dict(BASE); p['Eu']=650.
def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def f(t,q):
    a,b=sig(q[0]),sig(q[1])
    dP=p['fp']+(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+p['Rb']+p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    return [dP,dB]
q0=[np.log(.3/.7),np.log(.5/.5)]
tt=np.linspace(0,20000,400001)
s=solve_ivp(f,(0,20000),q0,rtol=1e-12,atol=1e-14,method='LSODA',t_eval=tt)
Y=s.y; a=sig(Y[0]); b=sig(Y[1])
m=tt>=10000
a2,b2,t2=a[m],b[m],tt[m]
print("alpha range [%.4f, %.4f] amp=%.4f"%(a2.min(),a2.max(),a2.max()-a2.min()))
print("beta  range [%.4f, %.4f] amp=%.4f"%(b2.min(),b2.max(),b2.max()-b2.min()))
idx=np.where((a2[:-1]>a2.mean())&(a2[1:]<=a2.mean()))[0]
per=np.diff(t2[idx]); print("periods: n=%d mean=%.4f sd=%.2e"%(len(per),per.mean(),per.std()))
# amplitude stability over successive windows
for k in range(8):
    lo=10000+k*1250
    mm=(tt>=lo)&(tt<lo+1250)
    print("  window %5d-%5d: amp_alpha=%.5f amp_beta=%.5f"%(lo,lo+1250,a[mm].max()-a[mm].min(),b[mm].max()-b[mm].min()))
print("thresholds: beta0=%.4f alpha0=%.4f"%(1-(p['Cp2']-p['fp'])/p['Rp2'],
      ((1-p['u1'])*p['Eu']-(p['Em']+p['Cb']+p['Rb']+p['fb1']))/(p['u2']*((1-p['u1'])*p['Eu']+p['fb2']))))
