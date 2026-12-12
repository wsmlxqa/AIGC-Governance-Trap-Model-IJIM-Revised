"""
Step 4 (lean): is the oscillatory cell a genuine attractor? Long horizon, several
initial conditions, amplitude/period estimate, and a check that it is not a slow
transient nor a boundary artifact.
"""
import numpy as np
from scipy.integrate import solve_ivp

BASE = dict(Cp1=50.0, Cp2=80.0, Rp1=40.0, Rp2=30.0, Em=80.0, Eu=200.0, Cb=60.0,
            Rb=25.0, fb1=50.0, fb2=100.0, Cu=5.0, fu=20.0, u1=0.6, u2=0.4, fp=30.0)

def rhs(t,x,p):
    a,b,g=np.clip(x,0,1)
    dP=p['fp']+g*(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+g*p['Rb']+(g+a*p['u2']*(1-g))*p['fb1']
        +a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU=(1-p['u2']*a)*(1-b)*p['fu']-p['Cu']
    return [a*(1-a)*dP,b*(1-b)*dB,g*(1-g)*dU]

def run(p, ic, T=40000.0, n=8001):
    return solve_ivp(rhs,(0,T),ic,args=(p,),rtol=1e-10,atol=1e-13,method='LSODA',
                     t_eval=np.linspace(0,T,n))

cells=[(65,0.3,650),(55,0.5,650),(60,0.4,650),(65,0.7,650)]
for (fp,u2,Eu) in cells:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    print(f"\n### fp={fp} u2={u2} Eu={Eu}")
    ends=[]
    for ic in [(0.30,0.50,0.40),(0.60,0.20,0.80),(0.10,0.80,0.10)]:
        s=run(p,ic); Y=s.y; T=s.t[-1]
        tail=Y[:, int(0.75*Y.shape[1]):]
        amp=tail.max(axis=1)-tail.min(axis=1)
        # period from mean crossings of beta
        bt=Y[1,int(0.75*Y.shape[1]):]; tt=s.t[int(0.75*Y.shape[1]):]
        d=bt-bt.mean(); idx=np.where(np.diff(np.sign(d))>0)[0]
        per=np.diff(tt[idx]).mean() if len(idx)>2 else float('nan')
        print(f"  IC{ic}: end={np.round(Y[:,-1],5)} amp={np.round(amp,5)} period(sign-cross)={per:.2f}")
        ends.append(Y[:,-1])
    print(f"  pairwise distance of end states: {np.round([np.linalg.norm(ends[i]-ends[j]) for i in range(3) for j in range(i+1,3)],5)}")
