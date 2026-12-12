# Replication package — *Conditional traps and the two faces of reactive governance*

Code, figures, tables and numerical logs for the manuscript

> **Conditional traps and the two faces of reactive governance: institutional deterrence,
> verification capacity, and the allocation of accountability in AI-generated short-video
> ecosystems**
> Manuscript ID **JJIM-D-26-00584R1** (second major revision), *International Journal of
> Information Management*.
> Current status: **under review**. The manuscript text is not deposited here; this
> repository holds the material needed to reproduce its analytical and numerical results.

---

## 1. What the package reproduces

The paper's claim is that the model, once corrected, supports a *conditional* trap and a
*sequencing* (not a strict-complementarity) account of platform accountability. Everything
in this repository serves the reproduction of that claim:

| Reproduced result | Where it is generated |
|---|---|
| Symbolic re-derivation of the replicator system (7) from the payoff matrix (Table 2), the Jacobian, and the eight corner eigenvalue triples | `code/01_symbolic.py` → `logs/01_symbolic.txt` |
| Scenario recomputation, analytical thresholds, 2×2 factorial design, attractor classification | `code/02_numeric.py` → `logs/02_numeric.txt` |
| Interior equilibria and attractor classification with a stiff integrator | `code/03_dynamics.py` → `logs/03_dynamics.txt` |
| Neutral-orbit amplitude and period across initial states | `code/10_orbit.py` → `logs/10_orbit.txt`, `logs/scan_policy.csv` |
| Finished paper figures 2–7 (PNG 220 dpi + vector PDF) | `code/13_rebuild.py` → `figures_paper/` |
| Diagnostic figures used during the revision | `code/08_figures.py` → `figures_diag/` |
| Independent MATLAB implementation: eight eigenvalue triples, scenario trajectories, orbit figure, factorial figure | `phase2/matlab/run_all.m` → `phase2/figures_matlab/` |

The two implementations (Python/SciPy and MATLAB) were written independently and agree
cell by cell on the eight eigenvalue triples; they also agree on the oscillatory amplitudes
(0.6172, 0.2371 and 0.9422 for the three initial states used in the paper).

---

## 2. Repository layout

```
code/                     Python 3 replication scripts (see §4 for order)
code/exploratory/         exploratory scripts kept for transparency; not needed to reproduce
figures_paper/            figures 1-8 of the revised manuscript (PDF; PNG where noted)
figures_diag/             diagnostic figures produced during the revision (PNG + PDF)
logs/                     raw stdout of every script — the provenance of each number
phase2/matlab/            MATLAB implementation (run_all.m + 5 functions)
phase2/figures_matlab/    MATLAB output: figures + table_eigenvalues.txt
```

Paths inside the scripts are resolved relative to the script's own location, so the
directory structure above must be preserved. `code/*.py` write to `../figures_paper`,
`../figures_diag` and `../logs`; `phase2/matlab/run_all.m` writes to
`../figures_matlab`.

Figure-to-file mapping: `fig1_framework.pdf` (Figure 1, institutional–technological–
behavioural framework), `fig2_regime_map` (governance regimes), `fig3_threshold`
(correct threshold *u*₂\* versus the submitted Equation (8)), `fig4_scenarios` (four
scenarios, three initial states), `fig5_reactive_equilibrium` (E₆), `fig6_oscillation`
(neutral band: time series + nested orbits), `fig7_factorial` (2×2 design),
`fig8_policy_framework.pdf` (policy framework).

---

## 3. Requirements

**Python** (tested with Python 3.13):

```
pip install -r requirements.txt
```

numpy, scipy, sympy, matplotlib. `code/11_build_report.py` additionally needs
`python-docx` and is only used to typeset the internal diagnostic report — it is not
required for any result in the paper.

**MATLAB** (tested with R2023b): base installation only, no toolboxes.
`run_all.m` is invoked as

```
cd phase2/matlab
matlab -batch "run_all"
```

Integration uses variable-step stiff solvers with relative tolerance ≤ 1e-10; the
tolerances, horizons and classification rules are set at the top of `13_rebuild.py` and
`run_all.m` and are stated in Section 5.1 of the manuscript.

---

## 4. How to reproduce, in order

```bash
python code/01_symbolic.py      # Table 2 -> Eq. (7) -> Jacobian -> 8 eigenvalue triples
python code/02_numeric.py       # scenarios, threshold u2*(E_u), factorial design
python code/03_dynamics.py      # interior dynamics and attractor classification
python code/10_orbit.py         # amplitude / period of the neutral orbits
python code/13_rebuild.py       # figures 2-7 of the revised manuscript (~20 s)
matlab -batch "run_all"         # independent check; run inside phase2/matlab
```

Expected agreement: `phase2/figures_matlab/table_eigenvalues.txt` must match Table 4 of
the manuscript entry by entry, and the printed amplitudes must match the values reported
in Section 5.5.

---

## 5. What was corrected relative to the submitted version

The revision corrects eight items (C1–C8, itemised in Appendix E of the manuscript). The
three that change results are:

1. **Equation (2)**, creator payoff E₁₂: the submitted expansion mixed *u*₂ and 1−*u*₂ in
   the cross terms. The correct term is −*α u*₂(1−*u*₁)*E*ᵤ; the residual is
   *E*ᵤ*α*(*γ*−1)(*u*₁−1)(2*u*₂−1), which vanishes at *u*₂ = 1/2 — the calibration used in
   the submitted Scenario I, which is why the error went unnoticed.
2. **Table 3 → Table 4**, creator-related eigenvalues of E₅ and E₇: the *u*₂*f*_b1 term was
   missing. With it restored, the submitted technological threshold (8) is no longer the
   solution of the stated inequality; the correct threshold is
   *u*₂\* = [(1−*u*₁)*E*ᵤ − *E*_m − *C*_b] / [(1−*u*₁)*E*ᵤ + *f*_b1 + *f*_b2].
3. **Scenario I and Scenario II outcomes.** The submitted trap is not stable at the
   submitted calibration (the creator eigenvalue at E₂ is +135); with the premium raised to
   *E*ᵤ = 650 the trap does stabilise, and that is the version reported. The submitted
   "stable limit cycle" does not exist under the published Equation (7); what exists is a
   band with no stable vertex, in which the amplitude is conserved rather than attracted.

---

## 6. How the results are verified

Every number in the paper is produced along two independent routes, and the two are
checked against each other:

* **symbolically** — the payoff expansion (2), the replicator system (7), the Jacobian and
  the eight corner eigenvalue triples are derived from the payoff matrix of Table 2
  (`code/01_symbolic.py`, SymPy);
* **numerically** — the same system is integrated and mapped twice, once in Python/SciPy
  (`code/13_rebuild.py`) and once in MATLAB (`phase2/matlab/run_all.m`), the two
  implementations having been written independently of each other.

The point of the second implementation is not redundancy for its own sake. Because the
Jacobian is diagonal at every vertex of the cube, the stability of the eight corner
profiles is an exact algebraic statement, and an independent implementation is what
confirms that the reported triples contain no transcription or sign error. The two
implementations agree cell by cell on all eight triples (`phase2/figures_matlab/table_eigenvalues.txt`)
and on the orbit amplitudes reported in Section 5.5 (0.6172, 0.2371, 0.9422).

Every script writes its raw output to `logs/`, so any figure or table entry in the paper
can be traced to the run that produced it. If you find a discrepancy, please open an issue:
correcting it is the purpose of depositing the package.

---

## 7. Parameter values

Baseline calibration (Table 5 of the manuscript): *C*_p1 = 50, *C*_p2 = 80,
*f*_p ∈ {30, 80, 120, 400}, *u*₁ = 0.6, *u*₂ ∈ [0.1, 0.9], *E*_m = 80,
*E*ᵤ ∈ {200, 650}, *C*_b = 60, *f*_b1 = 50, *f*_b2 = 100, *R*_b = 25, *C*_ᵤ = 5,
*f*_ᵤ = 20, *R*_p1 = 40, *R*_p2 = 30. Implied thresholds: Ēᵤ = 537.5,
*u*₂†(650) = 0.125, *u*₂\*(650) = 0.293. Initial states: (0.30, 0.50, 0.40) solid,
(0.10, 0.30, 0.20) dashed, (0.70, 0.70, 0.70) dotted; the oscillation figure adds
(0.30, 0.50, 0.99).

These values are **illustrative**, not estimated: they are benchmarked to the EU AI Act
penalty scale and to published deepfake-detection performance, as described in Section 5.1.
Threshold values are conditional on this calibration; see Section 6.4 of the manuscript.

---

## 8. Licence and citation

* Code (`code/`, `phase2/matlab/`): MIT — see `LICENSE`.
* Figures and tables (`figures_paper/`, `figures_diag/`, `logs/`): CC BY 4.0.

If you use this material, please cite the manuscript (see `CITATION.cff`). The author list
in `CITATION.cff` will be completed when the paper is accepted; until then cite the
manuscript by title and manuscript ID.

## 9. Contact

Juan Yu, Guangdong University of Technology — 1112311001@mail2.gdut.edu.cn
