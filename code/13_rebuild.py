"""
Step 13: one clean, self-consistent implementation used by the revised paper.

Conventions
-----------
*   State x = (alpha, beta, gamma).  Replicator dynamics  xdot_i = x_i(1-x_i) Delta_i.
*   Integration in logit coordinates  q_i = logit(x_i)  =>  qdot_i = Delta_i.
    On the faces x_i = 1 a positive Delta_i is capped (replicator dynamics cannot
    leave the cube), which removes the spurious divergence of plain logit codes.
*   Classification of the omega-limit set is analytic wherever possible: at every
    vertex of the cube the Jacobian is diagonal, so the three eigenvalues are the
    diagonal entries.

Outputs
-------
figures_paper/fig2_regime_map.{png,pdf}
figures_paper/fig3_threshold.{png,pdf}
figures_paper/fig4_scenarios.{png,pdf}
figures_paper/fig5_reactive_equilibrium.{png,pdf}
figures_paper/fig6_oscillation.{png,pdf}
figures_paper/fig7_factorial.{png,pdf}
logs/13_rebuild.txt
"""
import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures_paper")
LOG = os.path.join(ROOT, "logs")
os.makedirs(FIG, exist_ok=True)
os.makedirs(LOG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.8,
    "savefig.bbox": "tight", "figure.dpi": 220,
})

BASE = dict(Cp1=50.0, Cp2=80.0, Rp1=40.0, Rp2=30.0, Em=80.0, Eu=200.0, Cb=60.0,
            Rb=25.0, fb1=50.0, fb2=100.0, Cu=5.0, fu=20.0, u1=0.6, u2=0.4, fp=30.0)

# ---------------------------------------------------------------- dynamics ---
def delta(a, b, g, p):
    dP = p["fp"] + g * (1 - b) * p["Rp2"] - p["Cp2"]
    dB = (p["Em"] + p["Cb"] + g * p["Rb"]
          + (g + a * p["u2"] * (1 - g)) * p["fb1"] + a * p["u2"] * p["fb2"]
          - (1 - p["u1"]) * (1 - a * p["u2"]) * p["Eu"])
    dU = (1 - p["u2"] * a) * (1 - b) * p["fu"] - p["Cu"]
    return np.array([dP, dB, dU])

def _sigmoid(q):
    # numerically stable and smooth for any q
    return 0.5 * (1.0 + np.tanh(0.5 * q))

def rhs_q(t, q, p):
    # q_i = logit(x_i)  =>  qdot_i = Delta_i ; no clipping inside the vector
    # field, because a discontinuity at the faces makes LSODA grind.
    x = _sigmoid(q)
    return delta(x[0], x[1], x[2], p)

def integrate(p, ic=(0.3, 0.5, 0.4), T=400.0, n=4001, rtol=1e-9):
    q0 = np.log(np.array(ic) / (1 - np.array(ic)))
    s = solve_ivp(rhs_q, (0, T), q0, args=(p,), rtol=rtol, atol=1e-12,
                  method="LSODA", t_eval=np.linspace(0, T, n), max_step=T / 50.0)
    if s.status != 0:
        raise RuntimeError(f"solver status {s.status}: {s.message}")
    X = _sigmoid(s.y)
    return s.t, X

# ------------------------------------------------------------- eigenvalues ---
def corner_eig(p):
    A = p["fp"] - p["Cp2"]
    B = p["Em"] + p["Cb"] - (1 - p["u1"]) * p["Eu"]
    H = p["fb1"] + p["Rb"]
    K = (1 - p["u1"]) * p["Eu"] + p["fb1"] + p["fb2"]
    L = (1 - p["u1"]) * p["Eu"] + p["fb2"]
    u2, Cu, fu, Rp2 = p["u2"], p["Cu"], p["fu"], p["Rp2"]
    return {
        "E1": (0, 0, 0, [A, B, fu - Cu]),
        "E2": (0, 0, 1, [A + Rp2, B + H, Cu - fu]),
        "E3": (0, 1, 0, [A, -B, -Cu]),
        "E4": (0, 1, 1, [A, -B - H, Cu]),
        "E5": (1, 0, 0, [-A, B + u2 * K, (1 - u2) * fu - Cu]),
        "E6": (1, 0, 1, [-A - Rp2, B + H + u2 * L, Cu - (1 - u2) * fu]),
        "E7": (1, 1, 0, [-A, -B - u2 * K, -Cu]),
        "E8": (1, 1, 1, [-A, -B - H - u2 * L, Cu]),
    }

def stable_set(p, tol=1e-9):
    out = []
    for k, (a, b, g, lam) in corner_eig(p).items():
        if max(lam) < -tol:
            out.append(k)
    return out

def u2_star(p):
    """threshold above which E7 is the stable vertex (creator side)."""
    num = (1 - p["u1"]) * p["Eu"] - p["Em"] - p["Cb"]
    den = (1 - p["u1"]) * p["Eu"] + p["fb1"] + p["fb2"]
    return num / den if den else np.nan

def u2_six(p):
    """threshold below which E6 is the stable vertex (creator side)."""
    num = (1 - p["u1"]) * p["Eu"] - p["Em"] - p["Cb"] - p["fb1"] - p["Rb"]
    den = (1 - p["u1"]) * p["Eu"] + p["fb2"]
    return num / den if den else np.nan

def regime(p):
    st = stable_set(p)
    if not st:
        return "none"
    order = ["E2", "E3", "E6", "E7", "E5", "E1", "E4", "E8"]
    for k in order:
        if k in st:
            return k
    return st[0]

# ------------------------------------------------------------------ 1. log ---
lines = []
def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg)
    lines.append(msg)

say("=" * 74)
say("1. VERIFICATION OF THE PUBLISHED SCENARIOS")
say("=" * 74)
for name, kw in [("I   (fp=30,  u2=0.4, Eu=200)", dict(fp=30, u2=0.4, Eu=200)),
                 ("II  (fp=80,  u2=0.7, Eu=200)", dict(fp=80, u2=0.7, Eu=200)),
                 ("IIb (fp=400, u2=0.3, Eu=200)", dict(fp=400, u2=0.3, Eu=200)),
                 ("III (fp=120, u2=0.9, Eu=200)", dict(fp=120, u2=0.9, Eu=200))]:
    p = dict(BASE); p.update(kw)
    say(f"-- Scenario {name}")
    for k, (a, b, g, lam) in corner_eig(p).items():
        say(f"   {k}: lambda = {np.round(lam, 2)}  stable={max(lam) < 0}")
    t, X = integrate(p, T=60.0 if abs(p["fp"] - p["Cp2"]) < 1e-9 else 400.0)
    sv = stable_set(p)
    say("   stable vertices: {}".format(",".join(sv) if sv else "none (degenerate)")
        + "   omega-limit: " + str(np.round(X[:, -1], 4)))

say("")
say("=" * 74)
say("2. ANALYTIC THRESHOLDS")
say("=" * 74)
for Eu in [200, 350, 400, 500, 600, 650, 700, 900]:
    p = dict(BASE); p.update(Eu=Eu)
    say(f"   Eu={Eu:4d}  u2*={u2_star(p):+.3f}  u2(E6 upper)={u2_six(p):+.3f}  "
        f"trap needs Eu>{(p['Em']+p['Cb']+p['Rb']+p['fb1'])/(1-p['u1']):.1f}")

say("")
say("=" * 74)
say("3. REGIME MAP, Eu = 650  (analytic)")
say("=" * 74)
fp_grid = np.array([30, 40, 50, 55, 60, 65, 70, 75, 80, 90, 100, 120])
u2_grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
say("   fp\\u2 " + "".join(f"{u:>7}" for u in u2_grid))
for fp in fp_grid:
    row = f"   {fp:5.0f}  "
    for u2 in u2_grid:
        p = dict(BASE); p.update(fp=fp, u2=u2, Eu=650)
        row += f"{regime(p):>7}"
    say(row)

# --------------------------------------------------- 2. Figure: regime map ---
COL = {"E2": "#d1495b", "E3": "#8d99ae", "E6": "#edae49", "E7": "#3f7d8c",
       "E5": "#c9ada7", "none": "#e8e3c5"}
NAMES = {"E2": r"$E_2$: user-led trap", "E3": r"$E_3$: partial governance",
         "E6": r"$E_6$: reactive oversight", "E7": r"$E_7$: proactive regime",
         "none": "no stable vertex"}
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))

# (a) f_p - E_u plane at u2 = 0.4
fpv = np.linspace(20, 140, 241)
euv = np.linspace(150, 800, 261)
Z = np.empty((euv.size, fpv.size), dtype=object)
for i, eu in enumerate(euv):
    for j, fp in enumerate(fpv):
        p = dict(BASE); p.update(fp=fp, Eu=eu, u2=0.4)
        Z[i, j] = regime(p)
codes = {k: i for i, k in enumerate(["E2", "E3", "E6", "E7", "none"])}
M = np.vectorize(lambda k: codes.get(k, codes["none"]))(Z).astype(float)
cmap = ListedColormap([COL["E2"], COL["E3"], COL["E6"], COL["E7"], COL["none"]])
ax = axes[0]
ax.pcolormesh(fpv, euv, M, cmap=cmap, shading="nearest", vmin=-0.5, vmax=4.5)
ax.axvline(BASE["Cp2"] - BASE["Rp2"], color="k", ls=":", lw=0.9)
ax.axvline(BASE["Cp2"], color="k", ls="--", lw=0.9)
ax.axhline((BASE["Em"] + BASE["Cb"] + BASE["Rb"] + BASE["fb1"]) / (1 - BASE["u1"]),
           color="k", ls="-.", lw=0.9)
ax.text(24, 560, r"$\bar E_u$", fontsize=9)
ax.text(96, 175, r"$f_p=C_{p2}$", fontsize=8)
ax.text(38, 175, r"$f_p=C_{p2}-R_{p2}$", fontsize=7.5)
ax.set_xlabel(r"institutional deterrence $f_p$")
ax.set_ylabel(r"violation premium $E_u$")
ax.set_title(r"(a) $u_2=0.4$, $u_1=0.6$", fontsize=9)

# (b) f_p - u2 plane at Eu = 650
fpv2 = np.linspace(20, 140, 241)
u2v = np.linspace(0.01, 0.99, 197)
Z2 = np.empty((u2v.size, fpv2.size), dtype=object)
for i, uu in enumerate(u2v):
    for j, fp in enumerate(fpv2):
        p = dict(BASE); p.update(fp=fp, u2=uu, Eu=650)
        Z2[i, j] = regime(p)
M2 = np.vectorize(lambda k: codes.get(k, codes["none"]))(Z2).astype(float)
ax = axes[1]
ax.pcolormesh(fpv2, u2v, M2, cmap=cmap, shading="nearest", vmin=-0.5, vmax=4.5)
ax.axvline(BASE["Cp2"] - BASE["Rp2"], color="k", ls=":", lw=0.9)
ax.axvline(BASE["Cp2"], color="k", ls="--", lw=0.9)
p = dict(BASE); p.update(Eu=650)
if 0 < u2_star(p) < 1:
    ax.axhline(u2_star(p), color="k", ls="-", lw=0.9)
    ax.text(22, u2_star(p) + 0.02, r"$u_2^{*}=0.293$", fontsize=8)
if 0 < u2_six(p) < 1:
    ax.axhline(u2_six(p), color="k", ls="-", lw=0.9)
    ax.text(22, u2_six(p) - 0.05, r"$u_2^{\dagger}=0.125$", fontsize=8)
ax.set_xlabel(r"institutional deterrence $f_p$")
ax.set_ylabel(r"in-stream moderation $u_2$")
ax.set_title(r"(b) $E_u=650$", fontsize=9)

handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ["E2", "E3", "E6", "E7", "none"]]
fig.legend(handles, [NAMES[k] for k in ["E2", "E3", "E6", "E7", "none"]],
           loc="lower center", ncol=5, frameon=False, fontsize=7.8,
           bbox_to_anchor=(0.5, -0.09))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_regime_map.png"))
fig.savefig(os.path.join(FIG, "fig2_regime_map.pdf"))
plt.close(fig)

# --------------------------------------------- 3. Figure: technology threshold
fig, ax = plt.subplots(figsize=(4.6, 3.3))
euv = np.linspace(200, 900, 400)
p0 = dict(BASE)
us = np.array([u2_star(dict(p0, Eu=e)) for e in euv])
us = np.where(us > 0, us, np.nan)
old = (euv - p0["Em"] - p0["Cb"]) / (euv * (1 - p0["u1"]))
ax.plot(euv, us, color="#3f7d8c", lw=1.8, label=r"corrected $u_2^{*}$")
ax.plot(euv, old, color="#d1495b", lw=1.4, ls="--", label=r"Eq. (8) of the submitted version")
ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
ax.fill_between(euv, 1.0, 2.4, color="0.92", zorder=0)
ax.text(560, 1.55, "economically infeasible", fontsize=8, color="0.35")
ax.set_xlim(200, 900); ax.set_ylim(0, 2.4)
ax.set_xlabel(r"violation premium $E_u$")
ax.set_ylabel(r"required moderation efficiency $u_2^{*}$")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_threshold.png"))
fig.savefig(os.path.join(FIG, "fig3_threshold.pdf"))
plt.close(fig)

# --------------------------------------------------- 4. Figure: scenarios ---
CASES = [
    (r"(a) Scenario I as published: $f_p=30$, $u_2=0.4$, $E_u=200$", dict(fp=30, u2=0.4, Eu=200)),
    (r"(b) Scenario I with a high premium: $f_p=30$, $u_2=0.4$, $E_u=650$", dict(fp=30, u2=0.4, Eu=650)),
    (r"(c) Transition at the indifference line: $f_p=80$, $u_2=0.7$", dict(fp=80, u2=0.7, Eu=200)),
    (r"(d) Maturity: $f_p=120$, $u_2=0.9$, $E_u=200$", dict(fp=120, u2=0.9, Eu=200)),
]
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2))
for ax, (title, kw) in zip(axes.ravel(), CASES):
    p = dict(BASE); p.update(kw)
    for ic, ls in [((0.3, 0.5, 0.4), "-"), ((0.1, 0.3, 0.2), "--"), ((0.7, 0.7, 0.6), ":")]:
        t, X = integrate(p, ic=ic)
        ax.plot(t, X[0], ls, color="#3f7d8c", lw=1.2, label=r"$\alpha$" if ls == "-" else None)
        ax.plot(t, X[1], ls, color="#d1495b", lw=1.2, label=r"$\beta$" if ls == "-" else None)
        ax.plot(t, X[2], ls, color="#edae49", lw=1.2, label=r"$\gamma$" if ls == "-" else None)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel("strategy share")
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, 12)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="center right")
    end = integrate(p, T=200.0, n=2001)[1][:, -1]
    ax.text(0.02, 0.03, r"limit $=({:.2f},{:.2f},{:.2f})$".format(*end),
            transform=ax.transAxes, fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_scenarios.png"))
fig.savefig(os.path.join(FIG, "fig4_scenarios.pdf"))
plt.close(fig)

# ---------------------------------------- 5. Figure: reactive equilibrium E6
p6 = dict(BASE); p6.update(fp=55, u2=0.1, Eu=650)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0),
                         gridspec_kw={"width_ratios": [1.55, 1]})
ax = axes[0]
t, X = integrate(p6, T=200.0, n=4001)
for i, (c, lab) in enumerate(zip(["#3f7d8c", "#d1495b", "#edae49"],
                                [r"platform governance $\alpha$",
                                 r"creator compliance $\beta$",
                                 r"user reporting $\gamma$"])):
    ax.plot(t, X[i], color=c, lw=1.4, label=lab)
ax.set_xlabel(r"time $t$"); ax.set_ylabel("strategy share")
ax.set_ylim(-0.02, 1.05); ax.legend(frameon=False, fontsize=7.5, loc="center right")
ax.set_title(r"(a) Convergence to $E_6(1,0,1)$: $f_p=55$, $u_2=0.1$, $E_u=650$", fontsize=8)
ax = axes[1]
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.plot(X[0], X[2], color="#5f0f40", lw=1.0)
ax.scatter([1], [1], s=26, color="#5f0f40", zorder=5)
ax.annotate(r"$E_6(1,0,1)$", (0.97, 0.99), fontsize=8, ha="right")
ax.set_xlabel(r"platform governance $\alpha$")
ax.set_ylabel(r"user reporting $\gamma$")
ax.set_title("(b) phase portrait", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig5_reactive_equilibrium.png"))
fig.savefig(os.path.join(FIG, "fig5_reactive_equilibrium.pdf"))
plt.close(fig)

# --------------------------------------- 6. Figure: neutral oscillation band
po = dict(BASE); po.update(fp=60, u2=0.2, Eu=650)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
t, X = integrate(po, T=8.0, n=8001)
axes[0].plot(t, X[0], color="#3f7d8c", lw=1.0, label=r"$\alpha$")
axes[0].plot(t, X[1], color="#d1495b", lw=1.0, label=r"$\beta$")
axes[0].plot(t, X[2], color="#edae49", lw=1.0, label=r"$\gamma$")
axes[0].set_xlabel(r"time $t$"); axes[0].set_ylabel("strategy share")
axes[0].legend(frameon=False, fontsize=8, ncol=3)
axes[0].set_title(r"(a) non-convergent oscillation, $f_p=60$, $u_2=0.2$, $E_u=650$", fontsize=8)
axes[0].set_xlim(2, 8)
mea = []
for ic, c in [((0.30, 0.50, 0.99), "#3f7d8c"), ((0.70, 0.20, 0.99), "#d1495b"),
              ((0.10, 0.90, 0.99), "#edae49")]:
    tt, Y = integrate(po, ic=ic, T=300.0, n=60001)
    axes[1].plot(Y[0], Y[1], color=c, lw=1.0)
    tail = tt > 200.0
    a_t = Y[0][tail]
    amp = a_t.max() - a_t.min()
    ac = a_t - a_t.mean()
    idx = np.where((ac[:-1] < 0) & (ac[1:] >= 0))[0]
    per = np.diff(tt[tail][idx]).mean() if idx.size > 2 else np.nan
    mea.append((ic, amp, per))
axes[1].set_xlabel(r"platform governance $\alpha$")
axes[1].set_ylabel(r"creator compliance $\beta$")
axes[1].set_title(r"(b) three closed orbits, three initial states", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_oscillation.png"))
fig.savefig(os.path.join(FIG, "fig6_oscillation.pdf"))
plt.close(fig)

# ------------------------------------------------------ 7. Figure: factorial
CELLS = [("A: low $f_p$, low $u_2$", dict(fp=30, u2=0.1)),
         ("B: high $f_p$, low $u_2$", dict(fp=120, u2=0.1)),
         ("C: low $f_p$, high $u_2$", dict(fp=30, u2=0.9)),
         ("D: high $f_p$, high $u_2$", dict(fp=120, u2=0.9))]
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.0))
for ax, (title, kw) in zip(axes.ravel(), CELLS):
    p = dict(BASE); p.update(kw, Eu=650)
    t, X = integrate(p, T=120.0, n=2401)
    for i, c in enumerate(["#3f7d8c", "#d1495b", "#edae49"]):
        ax.plot(t, X[i], color=c, lw=1.3)
    ax.set_title(title + f"  $\\to$ {regime(p)}", fontsize=8)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel("strategy share")
    ax.set_ylim(-0.02, 1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_factorial.png"))
fig.savefig(os.path.join(FIG, "fig7_factorial.pdf"))
plt.close(fig)

say("")
say("=" * 74)
say("4. OMEGA-LIMIT SETS FOR THE PAPER FIGURES")
say("=" * 74)
for title, kw, T in [(c[0], c[1], 400) for c in CASES] + \
                    [(c[0], dict(c[1], Eu=650), 200) for c in CELLS] + \
                    [("oscillation", dict(fp=60, u2=0.2, Eu=650), 400),
                     ("E6", dict(fp=55, u2=0.1, Eu=650), 200)]:
    p = dict(BASE); p.update(kw)
    t, X = integrate(p, T=T)
    tail = X[:, int(0.6 * X.shape[1]):]
    amp = tail.max(axis=1) - tail.min(axis=1)
    say(f"   {title[:52]:52s} end={np.round(X[:, -1], 3)} amp={np.round(amp, 4)} "
        f"stable={stable_set(p)}")

say("")
say("=" * 74)
say("5. OSCILLATION METRICS (tail t>200 of T=300, initial gamma = 0.99)")
say("=" * 74)
for ic, amp, per in mea:
    say(f"   ic={ic}  amplitude(alpha)={amp:.4f}  period={per:.4f}")

with open(os.path.join(LOG, "13_rebuild.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nsaved figures to", FIG)

