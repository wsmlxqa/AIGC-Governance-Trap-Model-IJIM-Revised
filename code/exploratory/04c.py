import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
BASE=dict(Cp2=80.,Rp2=30.,Em=80.,Eu=200.,Cb=60.,Rb=25.,fb1=50.,fb2=100.,Cu=5.,fu=20.,u1=0.6,u2=0.4,fp=30.)
def face(a,b,p,g=1.0):
    dP=p['fp']+g*(1-b)*p['Rp2']-p['Cp2']
    dB=(p['Em']+p['Cb']+g*p['Rb']+(g+a*p['u2']*(1-g))*p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    return [a*(1-a)*dP,b*(1-b)*dB]
for (fp,u2,Eu) in [(65,0.3,650),(55,0.5,650),(65,0.7,650)]:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    print("### fp",fp,"u2",u2,"Eu",Eu)
    for guess in [(0.5,0.5),(0.9,0.1),(0.1,0.9)]:
        z,info,ier,_=fsolve(lambda z: face(z[0],z[1],p),[guess[0],guess[1]],full_output=True)
        if ier==1 and all(1e-9<v<1-1e-9 for v in z) and np.max(np.abs(face(z[0],z[1],p)))<1e-11:
            h=1e-7
            J=np.array([[(face(z[0]+h,z[1],p)[i]-face(z[0]-h,z[1],p)[i])/(2*h),
                         (face(z[0],z[1]+h,p)[i]-face(z[0],z[1]-h,p)[i])/(2*h)] for i in range(2)])
            ev=np.linalg.eigvals(J)
            print("   face eq",np.round(z,4),"eig",np.round(ev,5),"period~",round(2*np.pi/abs(ev[0].imag),1) if abs(ev[0].imag)>1e-8 else "-")
    s=solve_ivp(lambda t,x: face(x[0],x[1],p),(0,80000.),(0.3,0.5),rtol=1e-11,atol=1e-14,method='LSODA',t_eval=np.linspace(0,80000.,8001))
    Y=s.y
    for f in (0.1,0.25,0.5,0.75,0.95):
        seg=Y[:,int(f*8000):int(f*8000)+200]
        print("   T=%6.0f amp=%s"%(f*80000,np.round(seg.max(axis=1)-seg.min(axis=1),6)))
