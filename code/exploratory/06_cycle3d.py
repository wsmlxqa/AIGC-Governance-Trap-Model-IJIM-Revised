import numpy as np
from scipy.integrate import solve_ivp
BASE=dict(Cp1=50.,Cp2=80.,Rp1=40.,Rp2=30.,Em=80.,Eu=200.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.4,fp=30.)
def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def lrhs(t,q,p):
    a,b,g=sig(q[0]),sig(q[1]),sig(q[2])
    dP=p['fp']+g*(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+g*p['Rb']+(g+a*p['u2']*(1-g))*p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU=(1-p['u2']*a)*(1-b)*p['fu']-p['Cu']
    return [dP,dB,dU]
def metrics(Y,tt,t0):
    m=tt>=t0
    a,b,g=sig(Y[0,m]),sig(Y[1,m]),sig(Y[2,m])
    out={}
    for nm,s in (('alpha',a),('beta',b),('gamma',g)):
        out[nm]=(s.min(),s.max())
    d=a-a.mean(); idx=np.where((d[:-1]>0)&(d[1:]<=0))[0]
    per=np.diff(tt[m][idx]).mean() if len(idx)>2 else float('nan')
    return out,per
for (fp,u2,Eu) in [(65,0.3,650),(55,0.3,650),(65,0.5,650)]:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    print("### fp=%s u2=%s Eu=%s"%(fp,u2,Eu))
    for ic in [(0.3,0.5,0.4),(0.7,0.2,0.9),(0.05,0.95,0.6)]:
        q0=[np.log(ic[0]/(1-ic[0])),np.log(ic[1]/(1-ic[1])),np.log(ic[2]/(1-ic[2]))]
        s=solve_ivp(lrhs,(0,3000.),q0,args=(p,),rtol=1e-10,atol=1e-12,method='LSODA',t_eval=np.linspace(0,3000.,60001))
        Y=s.y; tt=s.t
        o1,per1=metrics(Y,tt,1500.); o2,per2=metrics(Y,tt,2900.)
        print("  IC",ic,"late amps",{k:tuple(round(v,4) for v in val) for k,val in o2.items()},"period=%.3f"%per2)
