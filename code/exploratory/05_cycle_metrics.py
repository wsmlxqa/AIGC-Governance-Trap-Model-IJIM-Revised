import numpy as np
from scipy.integrate import solve_ivp
BASE=dict(Cp2=80.,Rp2=30.,Em=80.,Eu=200.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.4,fp=30.)
def logit_rhs(t,q,p):
    a=1/(1+np.exp(-q[0])); b=1/(1+np.exp(-q[1]))
    dP=p['fp']+(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+p['Rb']+p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    return [dP,dB]
print("fp   u2    Eu  alpha[min,max]     beta[min,max]    period")
for (fp,u2,Eu) in [(55,0.3,650),(65,0.3,650),(75,0.3,650),(65,0.2,650),(65,0.5,650),(65,0.3,500),(65,0.3,900),(60,0.4,800)]:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    s=solve_ivp(logit_rhs,(0,20000.),[np.log(0.2/0.8),np.log(0.8/0.2)],args=(p,),rtol=1e-11,atol=1e-13,method='LSODA',t_eval=np.linspace(0,20000.,40001))
    Y=s.y; tt=s.t
    a=1/(1+np.exp(-Y[0,20000:])); b=1/(1+np.exp(-Y[1,20000:]))
    d=b-b.mean(); idx=np.where(np.diff(np.sign(d))>0)[0]
    per=np.diff(tt[20000:][idx]).mean() if len(idx)>2 else float('nan')
    print("%3d  %.2f  %4d  [%.4f,%.4f]  [%.4f,%.4f]  %6.2f"%(fp,u2,Eu,a.min(),a.max(),b.min(),b.max(),per))
