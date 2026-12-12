"""
Step 1: symbolic re-derivation of the tripartite evolutionary game from Table 2,
verification of Eq. (7), the Jacobian, and the eight corner eigenvalues.
Output: 01_symbolic.txt
"""
import sympy as sp

a, b, g = sp.symbols('alpha beta gamma', positive=True)
Cp1, Cp2, Rp1, Rp2, fp = sp.symbols('C_p1 C_p2 R_p1 R_p2 f_p', positive=True)
Em, Eu, Cb, Rb, fb1, fb2 = sp.symbols('E_m E_u C_b R_b f_b1 f_b2', positive=True)
Cu, fu, u1, u2, Vm, Vd = sp.symbols('C_u f_u u_1 u_2 V_m V_d', positive=True)

# ---------- Table 2 payoff matrix ----------
# platform payoff  P(alpha,beta,gamma)
P = {
 (1,1,1): -Cp1 - Cp2,
 (1,1,0): -Cp1 - Cp2,
 (1,0,1): -Cp1 - Cp2 - Rp1,
 (1,0,0): -Cp1 - Cp2 - Rp1,
 (0,1,1): -Cp1 - fp,
 (0,1,0): -Cp1 - fp,
 (0,0,1): -Cp1 - Rp1 - Rp2 - fp,
 (0,0,0): -Cp1 - Rp1 - fp,
}
# creator payoff C(alpha,beta,gamma)
C = {
 (1,1,1): Em, (1,1,0): Em, (0,1,1): Em, (0,1,0): Em,
 (1,0,1): (1-u1)*(1-u2)*Eu - Cb - fb1 - u2*fb2 - Rb,
 (1,0,0): (1-u1)*(1-u2)*Eu - Cb - u2*fb1 - u2*fb2,
 (0,0,1): (1-u1)*Eu - Cb - fb1 - Rb,
 (0,0,0): (1-u1)*Eu - Cb,
}
# user payoff U(alpha,beta,gamma)
U = {
 (1,1,1): Vm - Cu, (1,1,0): Vm, (0,1,1): Vm - Cu, (0,1,0): Vm,
 (1,0,1): -(1-u1)*(1-u2)*Vd - Cu + fu,
 (1,0,0): -(1-u1)*(1-u2)*Vd + u2*fu,
 (0,0,1): -(1-u1)*Vd - Cu + fu,
 (0,0,0): -(1-u1)*Vd,
}

def expected(tab, own_index):
    """expectation over the two opponent dimensions, own strategy given by own_index (0/1)."""
    tot = 0
    for (ka, kb, kg), val in tab.items():
        if (ka, kb, kg)[own_index] != own_index:
            continue
        j1, j2 = [x for i, x in enumerate((ka, kb, kg)) if i != own_index]
        w = {0: 1 - a, 1: a}
        tot += 0
    return tot

# explicit: platform E(alpha=1) vs E(alpha=0), averaging over beta,gamma
E21 = sp.expand(b*(P[(1,1,1)]*g + P[(1,1,0)]*(1-g)) + (1-b)*(P[(1,0,1)]*g + P[(1,0,0)]*(1-g)))
E22 = sp.expand(b*(P[(0,1,1)]*g + P[(0,1,0)]*(1-g)) + (1-b)*(P[(0,0,1)]*g + P[(0,0,0)]*(1-g)))
E11 = sp.expand(a*(C[(1,1,1)]*g + C[(1,1,0)]*(1-g)) + (1-a)*(C[(0,1,1)]*g + C[(0,1,0)]*(1-g)))
E12 = sp.expand(a*(C[(1,0,1)]*g + C[(1,0,0)]*(1-g)) + (1-a)*(C[(0,0,1)]*g + C[(0,0,0)]*(1-g)))
E31 = sp.expand(a*(U[(1,0,1)]*(1-b) + U[(1,1,1)]*b) + (1-a)*(U[(0,0,1)]*(1-b) + U[(0,1,1)]*b))
E32 = sp.expand(a*(U[(1,0,0)]*(1-b) + U[(1,1,0)]*b) + (1-a)*(U[(0,0,0)]*(1-b) + U[(0,1,0)]*b))

dP = sp.simplify(E21 - E22)
dB = sp.simplify(E11 - E12)
dU = sp.simplify(E31 - E32)

print("=== derived payoff differences ===")
print("dP =", sp.collect(sp.expand(dP), [g, b]))
print("dB =", sp.collect(sp.expand(dB), [g, a]))
print("dU =", sp.collect(sp.expand(dU), [a, b]))

# compare with manuscript Eq.(7)
man_dP = fp + g*(1-b)*Rp2 - Cp2
man_dB = Em + Cb + g*Rb + (g + a*u2*(1-g))*fb1 + a*u2*fb2 - (1-u1)*(1-a*u2)*Eu
man_dU = (1-u2*a)*(1-b)*fu - Cu
print("\ndP matches Eq(7):", sp.simplify(dP - man_dP) == 0)
print("dB matches Eq(7):", sp.simplify(dB - man_dB) == 0)
print("dU matches Eq(7):", sp.simplify(dU - man_dU) == 0)

# manuscript's inline E12 (line 200-204 of manuscript.tex)
man_E12 = ((1-u1)*Eu - Cb - g*fb1 - g*Rb - a*g*(1-u1)*u2*Eu
           - a*(1-g)*(1-u1)*(1-u2)*Eu - a*u2*(1-g)*fb1 - a*u2*fb2)
man_E31 = (b*Vm - Cu + (1-b)*fu - (1-b)*(1-u1)*Vd + a*(1-b)*(1-u1)*u2*Vd)
man_E32 = (b*Vm - (1-b)*(1-u1)*Vd + a*(1-b)*u2*fu + a*(1-b)*(1-u1)*u2*Vd)
print("\nmanuscript E12 identical to derived E12:", sp.simplify(E12 - man_E12) == 0)
print("manuscript E31 identical to derived E31:", sp.simplify(E31 - man_E31) == 0)
print("manuscript E32 identical to derived E32:", sp.simplify(E32 - man_E32) == 0)
print("residual E12(man) - E12(derived) =", sp.factor(sp.simplify(man_E12 - E12)))
print("residual E31(man) - E31(derived) =", sp.factor(sp.simplify(man_E31 - E31)))

# ---------- replicator system ----------
F = [a*(1-a)*dP, b*(1-b)*dB, g*(1-g)*dU]
X = [a, b, g]
J = sp.Matrix([[sp.diff(f, x) for x in X] for f in F])

print("\n=== Jacobian ===")
for i in range(3):
    print([sp.simplify(sp.factor(J[i, j])) for j in range(3)])

# ---------- corner eigenvalues ----------
print("\n=== corner eigenvalues (diagonal of J at vertices) ===")
corners = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]
eig = {}
for k, (aa, bb, gg) in enumerate(corners, start=1):
    vals = []
    for i, xi in enumerate(X):
        e = sp.simplify(J[i, i].subs({a: aa, b: bb, g: gg}))
        vals.append(sp.factor(e))
    off = [sp.simplify(J[i, j].subs({a: aa, b: bb, g: gg})) for i in range(3) for j in range(3) if i != j]
    assert all(v == 0 for v in off)
    eig[f"E{k}"] = vals
    print(f"E{k}({aa},{bb},{gg})", "l1 =", vals[0], "| l2 =", vals[1], "| l3 =", vals[2])
