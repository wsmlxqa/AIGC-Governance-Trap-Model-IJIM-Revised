import numpy as np
from scipy.integrate import solve_ivp
BASE=dict(Cp1=50.,Cp2=80.,Rp1=40.,Rp2=30.,Em=80.,Eu=200.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.4,fp=30.)
def rhs(t,x,p):
    a,b,g=np.clip(x,0,1)
    dP=p['fp']+g*(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+g*p['Rb']+(g+a*p['u2']*(1-g))*p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU=(1-p['u2']*a)*(1-b)*p['fu']-p['Cu']
    return [a*(1-a)*dP,b*(1-b)*dB,g*(1-g)*dU]
for (fp,u2,Eu) in [(65,0.3,650),(55,0.5,650)]:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    print("### fp=%s u2=%s Eu=%s"%(fp,u2,Eu))
    for ic in [(0.30,0.50,0.40),(0.60,0.20,0.80)]:
        s=solve_ivp(rhs,(0,5000.),ic,args=(p,),rtol=1e-9,atol=1e-12,method='LSODA',t_eval=np.linspace(0,5000.,2501))
        Y=s.y; tt=s.t
        tail=Y[:,1800:]; amp=tail.max(axis=1)-tail.min(axis=1)
        bt=Y[1,1800:]; d=bt-bt.mean(); idx=np.where(np.diff(np.sign(d))>0)[0]
        per=np.diff(tt[1800:][idx]).mean() if len(idx)>2 else float('nan')
        print("  IC",ic,"end",np.round(Y[:,-1],5),"amp",np.round(amp,5),"period",round(per,2),"min",np.round(Y.min(axis=1),4))
