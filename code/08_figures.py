"""Diagnostic figures for the second revision. Writes PNG + PDF into ../figures_diag/"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.integrate import solve_ivp

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures_diag')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

BASE = dict(Cp1=50., Cp2=80., Rp1=40., Rp2=30., Em=80., Eu=200., Cb=60., Rb=25.,
            fb1=50., fb2=100., Cu=5., fu=20., u1=0.6, u2=0.4, fp=30.)

def dP(a,b,g,p): return p['fp'] + g*(1-b)*p['Rp2'] - p['Cp2']
def dB(a,b,g,p):
    return (p['Em']+p['Cb']+g*p['Rb']+(g+a*p['u2']*(1-g))*p['fb1']
            + a*p['u2']*p['fb2'] - (1-p['u1'])*(1-a*p['u2'])*p['Eu'])
def dU(a,b,g,p): return (1-p['u2']*a)*(1-b)*p['fu'] - p['Cu']
def rhs(t,x,p):
    a,b,g = x
    return [a*(1-a)*dP(a,b,g,p), b*(1-b)*dB(a,b,g,p), g*(1-g)*dU(a,b,g,p)]

def eig(p):
    A=p['fp']-p['Cp2']; B=p['Em']+p['Cb']-(1-p['u1'])*p['Eu']; H=p['fb1']+p['Rb']
    K=(1-p['u1'])*p['Eu']+p['fb1']+p['fb2']; L=(1-p['u1'])*p['Eu']+p['fb2']; u2=p['u2']
    return {'E1':[A,B,p['fu']-p['Cu']], 'E2':[A+p['Rp2'],B+H,p['Cu']-p['fu']],
            'E3':[A,-B,-p['Cu']], 'E4':[A,-B-H,p['Cu']],
            'E5':[-A,B+u2*K,(1-u2)*p['fu']-p['Cu']], 'E6':[-A-p['Rp2'],B+H+u2*L,p['Cu']-(1-u2)*p['fu']],
            'E7':[-A,-B-u2*K,-p['Cu']], 'E8':[-A,-B-H-u2*L,p['Cu']]}

LABELS = ['E2 trap', 'E3 partial', 'E6 reactive', 'E7 mature', 'no stable profile']
COLORS = ['#c0392b', '#7f8c8d', '#e67e22', '#1f77b4', '#f1c40f']

def classify_cell(p):
    st = [k for k,v in eig(p).items() if max(v) < -1e-9]
    for key, lab in (('E2',0), ('E3',1), ('E6',2), ('E7',3)):
        if key in st: return lab
    return 4

def regime_panel(ax, xs, ys, xname, yname, fixed, title):
    Z = np.zeros((len(ys), len(xs)), dtype=int)
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            p = dict(BASE); p.update(fixed); p[xname] = xv; p[yname] = yv
            Z[i, j] = classify_cell(p)
    ax.imshow(Z, origin='lower', aspect='auto', cmap=ListedColormap(COLORS), vmin=0, vmax=4,
              extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation='nearest')
    ax.set_xlabel(xname.replace('fp', r'$f_p$').replace('u2', r'$u_2$'))
    ax.set_ylabel(yname.replace('Eu', r'$E_u$'))
    ax.set_title(title, fontsize=10)

# ---------- Fig 1: (fp, Eu) and (fp, u2) regime maps ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fp = np.linspace(0, 140, 281); Eu = np.linspace(150, 1000, 426)
regime_panel(axes[0], fp, Eu, 'fp', 'Eu', dict(u2=0.4),
             r'(a) $u_2=0.4$: deterrence vs illicit premium')
axes[0].axhline(537.5, color='k', ls=':', lw=1)
axes[0].text(2, 560, r'$E_u=537.5$: trap-stability boundary', fontsize=7)
for x, lab in ((50, r'$C_{p2}-R_{p2}$'), (80, r'$C_{p2}$')):
    axes[0].axvline(x, color='k', ls='--', lw=1)
    axes[0].text(x+1.5, 950, lab, fontsize=7, rotation=90, va='top')
u2 = np.linspace(0, 1, 401)
regime_panel(axes[1], fp, u2, 'fp', 'u2', dict(Eu=650),
             r'(b) $E_u=650$: deterrence vs verification capacity')
for x in (50, 80):
    axes[1].axvline(x, color='k', ls='--', lw=1)
axes[1].set_ylabel(r'$u_2$')
from matplotlib.patches import Patch
handles = [Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)]
fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(os.path.join(OUT, 'fig1_regime_maps.png'), dpi=220)
fig.savefig(os.path.join(OUT, 'fig1_regime_maps.pdf')); plt.close(fig)

# ---------- Fig 2: technology threshold ----------
fig, ax = plt.subplots(figsize=(5.2, 3.6))
Eu = np.linspace(200, 1000, 400)
new = (1-.6)*Eu - 80 - 60
new = np.maximum(new, 0)/((1-.6)*Eu + 50 + 100)
old = np.maximum((Eu - 80 - 60)/(Eu*(1-.6)), 0)
ax.plot(Eu, new, color='#1f77b4', lw=2, label=r'corrected: $u_2^*=\frac{(1-u_1)E_u-E_m-C_b}{(1-u_1)E_u+f_{b1}+f_{b2}}$')
ax.plot(Eu, old, color='#c0392b', lw=2, ls='--', label=r'manuscript Eq.(8): $\frac{E_u-E_m-C_b}{E_u(1-u_1)}$')
ax.axhline(1, color='k', lw=.8, ls=':')
ax.set_xlabel(r'illicit premium $E_u$'); ax.set_ylabel(r'required $u_2$')
ax.set_ylim(0, 2.2); ax.legend(fontsize=7, loc='upper left')
ax.set_title('the technology threshold is conditional on $E_u$', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_threshold.png'), dpi=220)
fig.savefig(os.path.join(OUT, 'fig2_threshold.pdf')); plt.close(fig)

# ---------- Fig 3: Scenario I recomputed vs corrected trap ----------
def traj(p, ic=(0.3, 0.5, 0.4), T=60., n=3001):
    s = solve_ivp(rhs, (0, T), ic, args=(p,), rtol=1e-10, atol=1e-12, method='LSODA',
                  t_eval=np.linspace(0, T, n), max_step=0.05)
    return s.t, s.y

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
p1 = dict(BASE); p1.update(fp=30, u2=0.4, Eu=200)
t, Y = traj(p1)
for k, (lab, c) in enumerate((('platform $\\alpha$', '#1f77b4'), ('creator $\\beta$', '#2ca02c'), ('user $\\gamma$', '#d62728'))):
    axes[0].plot(t, Y[k], color=c, lw=1.6, label=lab)
axes[0].set_title('(a) published Scenario I, $f_p=30,u_2=0.4,E_u=200$\nconverges to $E_3(0,1,0)$ — NOT the trap', fontsize=9)
axes[0].set_xlabel('model time'); axes[0].legend(fontsize=7, frameon=False)
p2 = dict(BASE); p2.update(fp=30, u2=0.4, Eu=650)
t2, Y2 = traj(p2)
for k, c in enumerate(('#1f77b4', '#2ca02c', '#d62728')):
    axes[1].plot(t2, Y2[k], color=c, lw=1.6)
axes[1].set_title('(b) same policy, $E_u=650$ (above 537.5)\nconverges to $E_2(0,0,1)$ — the trap', fontsize=9)
axes[1].set_xlabel('model time')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_scenario1.png'), dpi=220)
fig.savefig(os.path.join(OUT, 'fig3_scenario1.pdf')); plt.close(fig)

# ---------- Fig 4: the reporting-boundary relay cycle ----------
def sig(x): return 1/(1+np.exp(-np.clip(x, -500, 500)))
def face_rhs(t, q, p):
    a, b = sig(q[0]), sig(q[1])
    return [p['fp'] + (1-b)*p['Rp2'] - p['Cp2'],
            p['Em']+p['Cb']+p['Rb']+p['fb1']+a*p['u2']*p['fb2']-(1-p['u1'])*(1-a*p['u2'])*p['Eu']]

pc = dict(BASE); pc.update(fp=65, u2=0.3, Eu=650)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
for ic, c in (((.30, .50), '#1f77b4'), ((.70, .20), '#e67e22'), ((.10, .90), '#2ca02c')):
    q0 = [np.log(ic[0]/(1-ic[0])), np.log(ic[1]/(1-ic[1]))]
    s = solve_ivp(face_rhs, (0, 400), q0, args=(pc,), rtol=1e-11, atol=1e-13,
                  method='LSODA', t_eval=np.linspace(0, 400, 8001))
    a, b = sig(s.y[0]), sig(s.y[1])
    axes[0].plot(s.t, a, color=c, lw=1.0, alpha=.85)
    axes[0].plot(s.t, b, color=c, lw=1.0, ls='--', alpha=.85)
    axes[1].plot(a, b, color=c, lw=.9, alpha=.85)
axes[0].set_xlabel('model time'); axes[0].set_ylabel('strategy share')
axes[0].set_title('(a) $\\gamma\\equiv1$: $\\alpha$ (solid) and $\\beta$ (dashed) oscillate', fontsize=9)
axes[1].set_xlabel(r'platform proactivity $\alpha$'); axes[1].set_ylabel(r'creator compliance $\beta$')
axes[1].set_title('(b) phase portrait for three initial conditions', fontsize=9)
fig.suptitle(r'reporting-boundary relay cycle at $f_p=65,\ u_2=0.3,\ E_u=650$', fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .93]); fig.savefig(os.path.join(OUT, 'fig4_relay_cycle.png'), dpi=220)
fig.savefig(os.path.join(OUT, 'fig4_relay_cycle.pdf')); plt.close(fig)

# ---------- Fig 5: factorial A-D ----------
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.1), sharey=True)
cells = [('A: low $f_p$, low $u_2$', 30, 0.1, 'E2 trap'),
         ('B: high $f_p$, low $u_2$', 120, 0.1, 'E6 reactive'),
         ('C: low $f_p$, high $u_2$', 30, 0.9, 'E2 trap'),
         ('D: high $f_p$, high $u_2$', 120, 0.9, 'E7 mature')]
for ax, (title, fpv, u2v, out) in zip(axes, cells):
    p = dict(BASE); p.update(fp=fpv, u2=u2v, Eu=650)
    t, Y = traj(p, T=20., n=2001)
    for k, c in enumerate(('#1f77b4', '#2ca02c', '#d62728')):
        ax.plot(t, Y[k], color=c, lw=1.5)
    ax.set_title(f'{title}\n$\\rightarrow$ {out}', fontsize=8.5)
    ax.set_xlabel('model time')
axes[0].set_ylabel('strategy share')
fig.suptitle(r'factorial design at $E_u=650$: neither instrument alone breaks the trap', fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .9]); fig.savefig(os.path.join(OUT, 'fig5_factorial.png'), dpi=220)
fig.savefig(os.path.join(OUT, 'fig5_factorial.pdf')); plt.close(fig)
print('figures written to', OUT)
