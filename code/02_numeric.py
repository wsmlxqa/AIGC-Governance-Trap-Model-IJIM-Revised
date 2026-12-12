"""
Step 2: numerical diagnosis of the published scenarios, corner stability regions,
interior equilibria, and a systematic search for sustained oscillations.
Outputs: 02_numeric.txt, plus CSVs used by the figure script.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import itertools, csv, json

BASE = dict(Cp1=50.0, Cp2=80.0, Rp1=40.0, Rp2=30.0, Em=80.0, Eu=200.0, Cb=60.0,
            Rb=25.0, fb1=50.0, fb2=100.0, Cu=5.0, fu=20.0, u1=0.6, u2=0.4, fp=30.0)

def rhs(t, x, p):
    a, b, g = np.clip(x, 0.0, 1.0)
    dP = p['fp'] + g*(1-b)*p['Rp2'] - p['Cp2']
    dB = (p['Em'] + p['Cb'] + g*p['Rb'] + (g + a*p['u2']*(1-g))*p['fb1']
          + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU = (1-p['u2']*a)*(1-b)*p['fu'] - p['Cu']
    return [a*(1-a)*dP, b*(1-b)*dB, g*(1-g)*dU]

def corners_eig(p):
    A = p['fp'] - p['Cp2']; B = p['Em'] + p['Cb'] - (1-p['u1'])*p['Eu']
    H = p['fb1'] + p['Rb']
    K = (1-p['u1'])*p['Eu'] + p['fb1'] + p['fb2']
    L = (1-p['u1'])*p['Eu'] + p['fb2']
    u2 = p['u2']
    return {
      'E1': [A, B, p['fu']-p['Cu']],
      'E2': [A+p['Rp2'], B+H, p['Cu']-p['fu']],
      'E3': [A, -B, -p['Cu']],
      'E4': [A, -B-H, p['Cu']],
      'E5': [-A, B+u2*K, (1-u2)*p['fu']-p['Cu']],
      'E6': [-A-p['Rp2'], B+H+u2*L, p['Cu']-(1-u2)*p['fu']],
      'E7': [-A, -B-u2*K, -p['Cu']],
      'E8': [-A, -B-H-u2*L, p['Cu']],
    }

CORNER_XY = {'E1':(0,0,0),'E2':(0,0,1),'E3':(0,1,0),'E4':(0,1,1),
             'E5':(1,0,0),'E6':(1,0,1),'E7':(1,1,0),'E8':(1,1,1)}

def stable_corners(p, tol=1e-9):
    return [k for k, v in corners_eig(p).items() if max(v) < -tol]

# ---------------- 1. the three published scenarios ----------------
print("="*70); print("1. PUBLISHED SCENARIOS: REPORTED vs RECOMPUTED"); print("="*70)
scen = {
 'I  (Table 4: fp=30, u2=0.4)': dict(fp=30, u2=0.4),
 'II (Table 4: fp=80, u2=0.7)': dict(fp=80, u2=0.7),
 'II (Sect 5.4: fp=400,u2=0.3)': dict(fp=400, u2=0.3),
 'III(Table 4: fp=120,u2=0.9)': dict(fp=120, u2=0.9),
}
for name, upd in scen.items():
    p = dict(BASE); p.update(upd)
    print(f"\n--- {name}")
    for k in ['E2','E3','E7','E5']:
        print(f"   {k} eigenvalues = {[round(v,3) for v in corners_eig(p)[k]]}")
    print(f"   stable corners: {stable_corners(p)}")
    for ic in [(0.3,0.5,0.4),(0.1,0.3,0.2),(0.5,0.5,0.5),(0.7,0.7,0.6)]:
        s = solve_ivp(rhs, (0,300), ic, args=(p,), rtol=1e-10, atol=1e-12,
                      method='LSODA', dense_output=False, t_eval=[300.0])
        print(f"   IC{ic} -> {np.round(s.y[:,-1],4)}")

# ---------------- 2. where is the trap actually stable? ----------------
print("\n" + "="*70); print("2. TRAP E2 STABILITY REGION (analytic)"); print("="*70)
p = dict(BASE)
Eu_star = (p['Em'] + p['Cb'] + p['Rb'] + p['fb1'])/(1-p['u1'])
print(f"E2 l2 < 0 requires Eu > (Em+Cb+Rb+fb1)/(1-u1) = {Eu_star:.1f}")
print(f"E2 l1 < 0 requires fp < Cp2 - Rp2 = {p['Cp2']-p['Rp2']:.1f}")
print(f"E2 l3 < 0 requires fu > Cu  ({p['fu']} > {p['Cu']})")
print("NOTE: u2 does not appear in any E2 condition -> in-stream capacity cannot break the trap.")
print("NOTE: u1 does appear -> ex-ante screening breaks the trap.")

# ---------------- 3. E7 stability: when does a technology threshold bind? ----------------
print("\n" + "="*70); print("3. E7 stABILITY AND THE TECHNOLOGY THRESHOLD"); print("="*70)
def u2_threshold(p):
    """smallest u2>0 with (1-u1)(1-u2)Eu < Em + Cb + u2(fb1+fb2); None if already holds at u2=0"""
    num = (1-p['u1'])*p['Eu'] - p['Em'] - p['Cb']
    den = (1-p['u1'])*p['Eu'] + p['fb1'] + p['fb2']
    return 0.0 if num <= 0 else num/den
for Eu in [200, 350, 400, 500, 600, 650, 700, 900]:
    q = dict(BASE); q['Eu'] = Eu
    s = u2_threshold(q)
    print(f"   Eu={Eu:4d}: entrepreneur-side E7 condition satisfied for u2 > {s:.3f}"
          f"   (manuscript Eq.8 would say {max(0.0,(Eu-q['Em']-q['Cb'])/(Eu*(1-q['u1']))):.3f})")

# ---------------- 4. interior equilibria and oscillation search ----------------
print("\n" + "="*70); print("4. INTERIOR EQUILIBRIA AND SEARCH FOR SUSTAINED OSCILLATION"); print("="*70)

def interior_roots(p, na=400):
    """solve interior FOCs; returns list of (a,b,g) in (0,1)^3"""
    out = []
    if not (0 < p['Cp2']-p['fp'] < p['Rp2']):
        return out
    m = (p['Cp2']-p['fp'])/p['Rp2']
    n = p['Cu']/p['fu']
    for a in np.linspace(1e-6, 1-1e-6, na):
        den = 1 - a*p['u2']
        if den <= 1e-9: continue
        one_minus_b = n/den
        if not (0 < one_minus_b < 1): continue
        b = 1-one_minus_b
        g = m/one_minus_b
        if not (0 < g < 1): continue
        dB = (p['Em'] + p['Cb'] + g*p['Rb'] + (g + a*p['u2']*(1-g))*p['fb1']
              + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
        out.append((a, b, g, dB))
    return out

def jac_at(x, p):
    a, b, g = x
    dP = p['fp'] + g*(1-b)*p['Rp2'] - p['Cp2']
    dBv = (p['Em'] + p['Cb'] + g*p['Rb'] + (g + a*p['u2']*(1-g))*p['fb1']
           + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
    dU = (1-p['u2']*a)*(1-b)*p['fu'] - p['Cu']
    J = np.zeros((3,3))
    J[0,0] = (1-2*a)*dP
    J[0,1] = -a*(1-a)*g*p['Rp2']
    J[0,2] = a*(1-a)*(1-b)*p['Rp2']
    J[1,0] = b*(1-b)*(p['u2']*((1-p['u1'])*p['Eu'] + p['fb1'] + p['fb2']) - g*p['fb1']*p['u2'])
    J[1,1] = (1-2*b)*dBv
    J[1,2] = b*(1-b)*(p['Rb'] + (1-a*p['u2'])*p['fb1'])
    J[2,0] = -g*(1-g)*p['u2']*(1-b)*p['fu']
    J[2,1] = -g*(1-g)*(1-a*p['u2'])*p['fu']
    J[2,2] = (1-2*g)*dU
    return J

# scan the narrow determinate band fp in (Cp2-Rp2, Cp2)
best = None
rows = []
for fp in np.linspace(51, 79, 29):
    for u2 in np.linspace(0.05, 0.95, 19):
        for Eu in [200, 350, 500, 650, 800, 900]:
            q = dict(BASE); q.update(fp=fp, u2=u2, Eu=Eu)
            for (a, b, g, res) in interior_roots(q):
                if abs(res) > 2.0:      # keep only near-solutions of the third FOC
                    continue
                # refine on the full 3-equation system
                def F(z):
                    return rhs(0, z, q)
                sol, info, ier, msg = fsolve(F, [a,b,g], full_output=True)
                if ier != 1 or not all(1e-6 < v < 1-1e-6 for v in sol):
                    continue
                if np.max(np.abs(F(sol))) > 1e-10:
                    continue
                ev = np.linalg.eigvals(jac_at(sol, q))
                rows.append((fp, u2, Eu, *sol, *np.real(ev), *np.imag(ev)))
                if np.max(np.real(ev)) < 0 and abs(np.imag(ev)).max() > 1e-6:
                    if best is None: best = (fp, u2, Eu, sol, ev)
print(f"interior equilibria found: {len(rows)}")
if rows:
    arr = np.array(rows)
    print("max real part of interior eigenvalues:", round(arr[:,6:9].max(),4))
    stable_int = arr[arr[:,6:9].max(axis=1) < 0]
    print(f"locally stable interior equilibria: {len(stable_int)}")
    osc = arr[(arr[:,6:9].max(axis=1) < 0) & (np.abs(arr[:,9:12]).max(axis=1) > 1e-3)]
    print(f"stable INTERIOR FOCUS (damped spiral) cases: {len(osc)}")
    for r in osc[:8]:
        print("   fp=%.1f u2=%.2f Eu=%d  x*=%s  Re=%s Im=%s" %
              (r[0], r[1], r[2], np.round(r[3:6],3), np.round(r[6:9],3), np.round(r[9:12],3)))

# ---------------- 5. brute-force attractor classification ----------------
print("\n" + "="*70); print("5. ATTRACTOR CLASSIFICATION OVER (fp, u2) at selected Eu"); print("="*70)
def classify(p, ic=(0.3,0.5,0.4), T=4000.0):
    s = solve_ivp(rhs, (0,T), ic, args=(p,), rtol=1e-10, atol=1e-12, method='LSODA',
                  max_step=0.5, dense_output=True)
    z = s.y[:,-1]
    dist = {k: np.linalg.norm(z-np.array(v)) for k,v in CORNER_XY.items()}
    k = min(dist, key=dist.get)
    if dist[k] < 1e-6 and max(corners_eig(p)[k]) < -1e-8:
        return k, z
    # oscillation test: variance over the last quarter of the horizon
    tt = np.linspace(T*0.75, T, 3000)
    Y = s.sol(tt)
    amp = Y.max(axis=1) - Y.min(axis=1)
    if amp.max() < 1e-4:
        return 'interior-eq', z
    return 'non-corner dynamics', z

for Eu in [200, 650]:
    print(f"\n-- Eu={Eu}")
    for fp in [30, 55, 65, 75, 80, 120]:
        line = []
        for u2 in [0.1, 0.3, 0.5, 0.7, 0.9]:
            q = dict(BASE); q.update(fp=fp, u2=u2, Eu=Eu)
            k, _ = classify(q)
            line.append(f"u2={u2}:{k}")
        print(f"   fp={fp:3d} | " + " | ".join(line))

# ---------------- 6. factorial design ----------------
print("\n" + "="*70); print("6. FACTORIAL DESIGN (low/high fp x low/high u2)"); print("="*70)
for Eu in [200, 650]:
    print(f"\n-- Eu={Eu}")
    for label, fp, u2 in [('A baseline (low,low)',30,0.1),('B regulation only',120,0.1),
                          ('C technology only',30,0.9),('D joint',120,0.9)]:
        q = dict(BASE); q.update(fp=fp, u2=u2, Eu=Eu)
        k, z = classify(q)
        print(f"   {label:24s} fp={fp:3d} u2={u2}  eigenvalues(E_i)= "
              f"{ {kk: [round(v,1) for v in vv] for kk,vv in corners_eig(q).items() if kk in ('E2','E6','E7')} }  -> {k}")

# ---------------- 7. export scan for figures ----------------
with open('scan_policy.csv','w',newline='') as f:
    w = csv.writer(f); w.writerow(['fp','u2','Eu','stable'])
    for Eu in [200, 650]:
        for fp in np.linspace(0,160,33):
            for u2 in np.linspace(0,1,21):
                q = dict(BASE); q.update(fp=fp, u2=u2, Eu=Eu)
                w.writerow([round(fp,2), round(u2,2), Eu, '|'.join(stable_corners(q))])
print("\nwrote scan_policy.csv")
