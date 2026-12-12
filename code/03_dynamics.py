"""
Step 3 (rigorous): exact interior equilibria, their stability, robust corner
classification, and a decisive test for sustained oscillation.
"""
import numpy as np
from scipy.integrate import solve_ivp
import numpy.polynomial.polynomial as P

BASE = dict(Cp1=50.0, Cp2=80.0, Rp1=40.0, Rp2=30.0, Em=80.0, Eu=200.0, Cb=60.0,
            Rb=25.0, fb1=50.0, fb2=100.0, Cu=5.0, fu=20.0, u1=0.6, u2=0.4, fp=30.0)

def dP(a,b,g,p): return p['fp'] + g*(1-b)*p['Rp2'] - p['Cp2']
def dB(a,b,g,p):
    return (p['Em'] + p['Cb'] + g*p['Rb'] + (g + a*p['u2']*(1-g))*p['fb1']
            + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
def dU(a,b,g,p): return (1-p['u2']*a)*(1-b)*p['fu'] - p['Cu']
def rhs(t,x,p):
    a,b,g = np.clip(x,0,1)
    return [a*(1-a)*dP(a,b,g,p), b*(1-b)*dB(a,b,g,p), g*(1-g)*dU(a,b,g,p)]

def jac(x,p):
    a,b,g = x
    J = np.zeros((3,3)); h=1e-7
    for j in range(3):
        e=np.zeros(3); e[j]=h
        J[:,j] = (np.array(rhs(0,x+e,p))-np.array(rhs(0,x-e,p)))/(2*h)
    return J

def corners_eig(p):
    A=p['fp']-p['Cp2']; B=p['Em']+p['Cb']-(1-p['u1'])*p['Eu']; H=p['fb1']+p['Rb']
    K=(1-p['u1'])*p['Eu']+p['fb1']+p['fb2']; L=(1-p['u1'])*p['Eu']+p['fb2']; u2=p['u2']
    return {'E1':[A,B,p['fu']-p['Cu']], 'E2':[A+p['Rp2'],B+H,p['Cu']-p['fu']],
            'E3':[A,-B,-p['Cu']], 'E4':[A,-B-H,p['Cu']],
            'E5':[-A,B+u2*K,(1-u2)*p['fu']-p['Cu']], 'E6':[-A-p['Rp2'],B+H+u2*L,p['Cu']-(1-u2)*p['fu']],
            'E7':[-A,-B-u2*K,-p['Cu']], 'E8':[-A,-B-H-u2*L,p['Cu']]}
CX={'E1':(0,0,0),'E2':(0,0,1),'E3':(0,1,0),'E4':(0,1,1),'E5':(1,0,0),'E6':(1,0,1),'E7':(1,1,0),'E8':(1,1,1)}

def interior_equilibria(p):
    """Delta_P=0, Delta_U=0, Delta_B=0 in (0,1)^3.  s = 1-alpha*u2."""
    if not (0 < p['Cp2']-p['fp'] < p['Rp2']): return []
    m=(p['Cp2']-p['fp'])/p['Rp2']; n=p['Cu']/p['fu']
    if n<=0: return []
    # dB as a function of s (quadratic): use polynomial arithmetic
    # gamma = m*s/n ; 1-gamma = 1-m*s/n ; alpha*u2 = 1-s ; (1-u1)*s*Eu
    c0 = p['Em']+p['Cb']            # constant
    # gamma*Rb  -> (m*Rb/n) s
    # [gamma + (1-s)(1-gamma)]*fb1 = [m s/n + (1-s)(1- m s/n)]*fb1
    #    (1-s)(1-ms/n) = 1 - ms/n - s + m s^2/n
    #   sum = 1 - s + m s^2/n
    # (1-s)*fb2
    # - (1-u1)*s*Eu
    coef = [0.0]*3
    coef[0] += c0 + p['fb1']
    coef[1] += m*p['Rb']/n - p['fb1'] - p['fb2'] - (1-p['u1'])*p['Eu']
    coef[2] += m*p['fb1']/n
    roots=[]
    if abs(coef[2])<1e-14:
        if abs(coef[1])>1e-14: roots=[-coef[0]/coef[1]]
    else:
        roots = np.roots([coef[2],coef[1],coef[0]])
        roots = [r.real for r in roots if abs(r.imag)<1e-9]
    out=[]
    for s in roots:
        if not (1-p['u2'] < s < 1.0): continue
        a=(1-s)/p['u2']; one_b=n/s
        if not (0<a<1 and 0<one_b<1): continue
        b=1-one_b; g=m*s/n
        if not (0<g<1): continue
        if max(abs(dP(a,b,g,p)),abs(dB(a,b,g,p)),abs(dU(a,b,g,p)))>1e-9: continue
        out.append((a,b,g))
    return out

def classify(p, ic=(0.3,0.5,0.4), T=3000.0, npts=6001):
    tt=np.linspace(0,T,npts)
    s=solve_ivp(rhs,(0,T),ic,args=(p,),rtol=1e-10,atol=1e-13,method='LSODA',t_eval=tt)
    if s.status!=0 or s.t[-1]<T-1e-6:
        return 'integraiton-failed',None
    Y=s.y; z=Y[:,-1]
    d={k:np.linalg.norm(z-np.array(v)) for k,v in CX.items()}
    k=min(d,key=d.get)
    if d[k]<1e-5 and max(corners_eig(p)[k])<-1e-8: return k,Y
    tail=Y[:,int(0.7*npts):]
    amp=(tail.max(axis=1)-tail.min(axis=1))
    if amp.max()<1e-5: return 'interior-eq',Y
    return 'OSCILLATION',Y

print("="*72); print("A. EXACT INTERIOR EQUILIBRIA AND STABILITY, Eu=650 crop"); print("="*72)
for fp in [55,60,65,70,75,79]:
    for u2 in [0.2,0.3,0.4,0.5,0.6]:
        p=dict(BASE); p.update(fp=fp,u2=u2,Eu=650)
        eqs=interior_equilibria(p)
        msg=[]
        for x in eqs:
            ev=np.linalg.eigvals(jac(x,p))
            msg.append(f"x*={np.round(x,3)} Re={np.round(ev.real,2)} Im={np.round(ev.imag,2)}")
        print(f"fp={fp} u2={u2}: {len(eqs)} interior -> {msg if msg else 'none'}")

print("\n"+"="*72); print("B. ATTRACTOR CLASSIFICATION (robust)"); print("="*72)
for Eu in [200,650]:
    print(f"\n-- Eu={Eu}")
    hdr="fp\\u2  " + "".join(f"{u:>22}" for u in [0.1,0.3,0.5,0.7,0.9])
    print(hdr)
    for fp in [30,45,55,65,75,80,100,120]:
        row=f"{fp:5d}  "
        for u2 in [0.1,0.3,0.5,0.7,0.9]:
            p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
            k,_=classify(p); row+=f"{k:>22}"
        print(row)

print("\n"+"="*72); print("C. DECISIVE OSCILLATION TEST at candidate points (T=20000)"); print("="*72)
for (fp,u2,Eu) in [(65,0.3,650),(70,0.35,650),(60,0.25,650),(65,0.4,500),(75,0.3,700)]:
    p=dict(BASE); p.update(fp=fp,u2=u2,Eu=Eu)
    k,Y=classify(p,T=20000.0,npts=20001)
    if Y is None: print(fp,u2,Eu,"->",k); continue
    a,b,g=Y[:,-1]
    tail=Y[:,15000:]
    amp=(tail.max(axis=1)-tail.min(axis=1))
    # zero-crossing based period estimate on (beta - mean)
    print(f"fp={fp} u2={u2} Eu={Eu}: {k:12s} end=({a:.4f},{b:.4f},{g:.4f}) amp={np.round(amp,5)}")
