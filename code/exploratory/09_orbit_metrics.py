import numpy as np
from scipy.integrate import solve_ivp
BASE=dict(Cp2=80.,Rp2=30.,Em=80.,Eu=650.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.3,fp=65.)
def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def f(t,q):
    a,b=sig(q[0]),sig(q[1])
    return [BASE['fp']+(1-b)*BASE['Rp2']-BASE['Cp2'],
            BASE['Em']+BASE['Cb']+BASE['Rb']+BASE['fb1']+a*BASE['u2']*BASE['fb2']-(1-BASE['u1'])*(1-a*BASE['u2'])*BASE['Eu']]
for ic in [(0.30,0.50),(0.70,0.20),(0.10,0.90)]:
    q0=[np.log(ic[0]/(1-ic[0])),np.log(ic[1]/(1-ic[1]))]
    T=200000.; tt=np.linspace(0,T,200001)
    s=solve_ivp(f,(0,T),q0,rtol=1e-12,atol=1e-14,method='LSODA',t_eval=tt)
    a,b=sig(s.y[0]),sig(s.y[1])
    for lo in (1000.,10000.,100000.,190000.):
        m=(tt>=lo)&(tt<lo+10000)
        if m.sum()<10: continue
        idx=np.where((a[m][:-1]>a[m].mean())&(a[m][1:]<=a[m].mean()))[0]
        per=np.diff(tt[m][idx]).mean() if len(idx)>2 else float('nan')
        print("IC",ic,"t>%6.0f amp_a=%.5f amp_b=%.5f range_a=[%.3f,%.3f] range_b=[%.3f,%.3f] period=%.3f"%(
              lo,a[m].max()-a[m].min(),b[m].max()-b[m].min(),a[m].min(),a[m].max(),b[m].min(),b[m].max(),per))
