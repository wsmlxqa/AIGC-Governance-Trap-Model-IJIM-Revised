"""Resolve ambiguous cells with a correct logit-coordinate integration.

x = sigmoid(q), so  qdot = Delta(x).  Integrating q keeps the dynamics
well-conditioned near the faces of the unit cube.
"""
import numpy as np
from scipy.integrate import solve_ivp

BASE = dict(Cp1=50.0, Cp2=80.0, Rp1=40.0, Rp2=30.0, Em=80.0, Eu=650.0, Cb=60.0,
            Rb=25.0, fb1=50.0, fb2=100.0, Cu=5.0, fu=20.0, u1=0.6, u2=0.5, fp=75.0)

def deltas(a, b, g, p):
    dP = p['fp'] + g*(1-b)*p['Rp2'] - p['Cp2']
    dB = (p['Em'] + p['Cb'] + g*p['Rb'] + (g + a*p['u2']*(1-g))*p['fb1']
          + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU = (1-p['u2']*a)*(1-b)*p['fu'] - p['Cu']
    return dP, dB, dU

def rhs(t, q, p):
    x = 1.0/(1.0+np.exp(-np.clip(q, -50, 50)))
    return list(deltas(x[0], x[1], x[2], p))

def run(p, ic=(0.3, 0.5, 0.4), T=5000.0, n=20001):
    q0 = np.log(np.array(ic)/(1-np.array(ic)))
    s = solve_ivp(rhs, (0, T), q0, args=(p,), rtol=1e-11, atol=1e-13,
                  method='LSODA', t_eval=np.linspace(0, T, n), max_step=np.inf)
    X = 1.0/(1.0+np.exp(-np.clip(s.y, -50, 50)))
    return X

CELLS = [(30,0.1),(30,0.9),(55,0.1),(55,0.2),(55,0.3),(65,0.2),(65,0.4),
         (75,0.3),(75,0.5),(79,0.5),(80,0.5),(100,0.2),(120,0.9),(45,0.1),(50,0.1)]
print("Eu=650, ic=(0.3,0.5,0.4), T=5000")
for fp, u2 in CELLS:
    p = dict(BASE); p.update(fp=fp, u2=u2)
    X = run(p)
    tail = X[:, 15000:]
    amp = tail.max(axis=1) - tail.min(axis=1)
    end = X[:, -1]
    print(f"fp={fp:5.1f} u2={u2:.2f} end=({end[0]:.4f},{end[1]:.4f},{end[2]:.4f}) "
          f"amp={amp.round(4)} D={np.array(deltas(*end,p)).round(3)}")
