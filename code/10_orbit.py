import numpy as np
from scipy.integrate import solve_ivp
P=dict(Cp2=80.,Rp2=30.,Em=80.,Eu=650.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.3,fp=65.)
def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def f(t,q):
    a,b=sig(q[0]),sig(q[1])
    return [P['fp']+(1-b)*P['Rp2']-P['Cp2'],
            P['Em']+P['Cb']+P['Rb']+P['fb1']+a*P['u2']*P['fb2']-(1-P['u1'])*(1-a*P['u2'])*P['Eu']]
for ic in [(0.30,0.50),(0.70,0.20),(0.10,0.90)]:
    q0=[np.log(ic[0]/(1-ic[0])),np.log(ic[1]/(1-ic[1]))]
    T=2000.; tt=np.linspace(0,T,100001)
    s=solve_ivp(f,(0,T),q0,rtol=1e-11,atol=1e-13,method='LSODA',t_eval=tt)
    a,b=sig(s.y[0]),sig(s.y[1])
    m=tt>=1000
    a2,b2,t2=a[m],b[m],tt[m]
    idx=np.where((a2[:-1]>a2.mean())&(a2[1:]<=a2.mean()))[0]
    per=np.diff(t2[idx])
    print("IC%s  alpha[%.3f,%.3f] beta[%.3f,%.3f] period_mean=%.4f  n=%d  amp_trend first/last=%.5f/%.5f"%(
        ic,a2.min(),a2.max(),b2.min(),b2.max(),per.mean(),len(per),
        (a2[:5000].max()-a2[:5000].min()),(a2[-5000:].max()-a2[-5000:].min())))
