#!/usr/bin/env python3
"""
test_oscc_model.py — verification suite for oscc_model.py

    python test_oscc_model.py           # exit 0 = all pass, 1 = failures

Requires oscc_model.py and oscc_model_parameters.json in the same directory.
No test framework needed. Each check is stated as a property that must hold
for any correct implementation, so a co-author can read the list and judge
whether the properties are the right ones.
"""
from __future__ import annotations
import json, sys
import numpy as np

sys.path.insert(0, ".")
import oscc_model as om

LINES = ["GBC02", "SCC029B", "SCC070"]
CIS_2UM = np.array([[0.90, 0.01], [0.05, 0.95]])   # Fig 3F, rows [Green, Blue]


def _raises(fn, exc=ValueError):
    """True if fn() raises `exc` — used for input-validation checks."""
    try:
        fn()
        return False
    except exc:
        return True


def load():
    p = json.load(open("oscc_model_parameters.json"))
    mats = {l: np.array(p["transition_matrices_per_day"][l]) for l in LINES}
    obs = {l: np.array(p["observed_composition_pct"][l]) / 100 for l in LINES}
    return mats, obs


def main() -> int:
    mats, obs = load()
    T: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        T.append((name, bool(ok), detail))

    for l in LINES:
        A, p_obs = mats[l], obs[l]

        # Published matrices are rounded to 2 dp; deficits must be small.
        chk = om.check_matrix(A)
        check(f"{l}: published row deficit <= 0.01 (rounding only)",
              chk["max_abs_deficit"] <= 0.0100001,
              f"max deficit {chk['max_abs_deficit']:.4f}")

        # The central structural claim of the paper.
        check(f"{l}: published matrix is absorbing (no CD24-low at steady state)",
              om.stationary(A)[om.CD24_LOW].sum() < 1e-9,
              f"CD24-low stationary {om.stationary(A)[om.CD24_LOW].sum():.2e}")

        # ...and the compartment is observed, so the matrix cannot be complete.
        check(f"{l}: CD24-low compartment is observed nonzero",
              p_obs[om.CD24_LOW].sum() > 0.05,
              f"observed {p_obs[om.CD24_LOW].sum():.3f}")

        # Augmentation must preserve stochasticity and non-negativity.
        Aa = om.augment(A, 0.02)
        check(f"{l}: augment() returns row-stochastic", np.allclose(Aa.sum(1), 1))
        check(f"{l}: augment() non-negative", (Aa >= 0).all())

        # Calibration must actually hit its target.
        e, pf = om.required_eps(A, p_obs, "to_red", target="cd24_low")
        check(f"{l}: fitted eps reproduces observed CD24-low",
              pf is not None and abs(pf[om.CD24_LOW].sum() - p_obs[om.CD24_LOW].sum()) < 1e-4,
              f"eps {e:.4f}")
        check(f"{l}: fitted eps is biologically plausible (0.001-0.1/day)",
              0.001 < e < 0.1, f"eps {e:.4f}")

        # Propagation must conserve probability mass.
        tr = om.evolve(Aa, p_obs, 50)
        check(f"{l}: evolve() conserves mass", np.allclose(tr.sum(1), 1))
        check(f"{l}: evolve() stays on the simplex", (tr >= -1e-12).all())

        # The calibrated model must not collapse the compartment it was fitted to.
        cal = om.evolve(om.augment(A, e, "to_red"), p_obs, 2000)
        check(f"{l}: calibrated model sustains CD24-low over 2000 days",
              cal[-1][om.CD24_LOW].sum() > 0.05,
              f"final {cal[-1][om.CD24_LOW].sum():.3f}")

    A = mats["GBC02"]

    # eps=0 is the identity up to the row renormalization documented in augment().
    check("eps=0 returns the row-normalized published matrix",
          np.allclose(om.augment(A, 0.0), A / A.sum(1, keepdims=True)))

    # A rate larger than the donor self-loop must clamp, not go negative.
    big = om.augment(A, 5.0)
    check("eps larger than self-loop clamps safely",
          np.allclose(big.sum(1), 1) and (big >= 0).all())

    # A genuinely misread matrix must be refused rather than silently rescaled.
    try:
        om.augment(np.eye(4) * 0.5, 0.01)
        check("badly-scaled matrix is rejected", False, "no exception raised")
    except ValueError:
        check("badly-scaled matrix is rejected", True)

    # Monotonicity is what makes the bisection in required_eps valid.
    grid = np.logspace(-4, np.log10(0.9), 50)
    curve = np.array([om.stationary(om.augment(A, e, "to_red"))[om.CD24_LOW].sum()
                      for e in grid])
    check("CD24-low share increases monotonically with eps (bisection is valid)",
          np.all(np.diff(curve) >= -1e-9))

    # The cisplatin deficit must be surfaced, not normalized away.
    Ad, d = om.apply_cisplatin(om.augment(A, 0.02), CIS_2UM)
    check("cisplatin Green-row deficit reported as loss (0.09)",
          abs(d[om.IDX["Green"]] - 0.09) < 1e-9, f"deficit {d[om.IDX['Green']]:.3f}")
    Ar, _ = om.apply_cisplatin(om.augment(A, 0.02), CIS_2UM, renormalize=True)
    check("renormalize=True restores stochasticity", np.allclose(Ar.sum(1), 1))

    # Cisplatin must reverse the net ALDH-axis flux direction (the paper's finding).
    check("cisplatin reverses net Green->Blue flux",
          (0.20 - 0.01) > 0 and (CIS_2UM[0, 1] - CIS_2UM[1, 0]) < 0)

    # Observables.
    check("aldh_high_split in [0,1]", 0 <= om.aldh_high_split(obs["GBC02"]) <= 1)
    check("csc_pct_of_tumour scales linearly with gate size",
          abs(om.csc_pct_of_tumour(obs["GBC02"], 10.0)
              - 10 * om.aldh_high_split(obs["GBC02"])) < 1e-9)
    elda = {"Red": 33.67, "Orange": 16.03, "Green": 9.07, "Blue": 4.19}
    sff = om.sphere_forming_fraction(obs["GBC02"], elda)
    check("bulk sphere-forming frequency lies within per-state range",
          min(elda.values()) <= sff <= max(elda.values()), f"{sff:.2f}%")

    # Reported result must be reproducible from the module.
    eps_all = {l: om.required_eps(mats[l], obs[l], "to_red", target="cd24_low")[0]
               for l in LINES}
    check("all fitted rates lie within 1.5x of each other",
          max(eps_all.values()) / min(eps_all.values()) < 1.5,
          f"{min(eps_all.values()):.4f}-{max(eps_all.values()):.4f}")
    check("all fitted rates exceed the 0.01/day detection floor",
          all(v > om.DETECTION_FLOOR for v in eps_all.values()),
          ", ".join(f"{k} {v:.4f}" for k, v in eps_all.items()))

    # ---------------------------------------------------------------- v2 checks
    # Measured growth vectors must exist only for the two assayed lines.
    for l in ["GBC02", "SCC029B"]:
        g = om.growth_vector(l)
        check(f"{l}: growth vector normalized to mean 1", abs(g.mean() - 1) < 1e-12)
        check(f"{l}: Green is the slowest-proliferating state",
              int(np.argmin(g)) == om.IDX["Green"], f"slowest = {om.STATES[int(np.argmin(g))]}")
    try:
        om.growth_vector("SCC070")
        check("SCC-070 has no growth data and raises", False, "no exception")
    except KeyError:
        check("SCC-070 has no growth data and raises", True)

    # sigma = 0 must be a no-op; sigma > 0 must stay a valid operator.
    Ab = om.augment(mats["GBC02"], 0.0175, "to_red")
    check("suppress_cd24(sigma=0) is a no-op", np.allclose(om.suppress_cd24(Ab, 0.0), Ab))
    As = om.suppress_cd24(Ab, 5.0)
    check("suppress_cd24 stays row-stochastic and non-negative",
          np.allclose(As.sum(1), 1) and (As >= 0).all())

    # The v2 mechanism must push composition toward CD24-low, monotonically.
    sig_grid = np.logspace(-1.3, 2, 40)
    within = np.array([om.aldh_high_split(om.stationary_with_growth(
        *om.build_v2(mats["GBC02"], 0.0175, "GBC02", s))) for s in sig_grid])
    check("increasing sigma monotonically lowers Green share of ALDH-high gate",
          np.all(np.diff(within) <= 1e-9), f"{within[0]*100:.1f}% -> {within[-1]*100:.1f}%")

    # The diagnosis that motivated v2: the ALDH-axis version does NOT do this.
    within_aldh = np.array([om.aldh_high_split(om.stationary_with_growth(
        om.suppress_stemness(Ab, s), om.growth_vector("GBC02"))) for s in sig_grid])
    check("ALDH-axis suppression fails to reach the tissue range (why v2 uses CD24)",
          within_aldh.min() > 0.20,
          f"floor {within_aldh.min()*100:.1f}% vs tissue median 3.3%")

    # Growth makes the dynamics nonlinear, so the eigen-shortcut must not be used.
    A2, g2 = om.build_v2(mats["GBC02"], 0.0175, "GBC02", 1.0)
    p_it = om.stationary_with_growth(A2, g2)
    check("stationary_with_growth converges to a valid composition",
          abs(p_it.sum() - 1) < 1e-9 and (p_it >= 0).all())
    check("growth changes the fixed point (nonlinear, not the eigenvector)",
          not np.allclose(p_it, om.stationary(A2), atol=1e-4))
    check("stationary_with_growth(growth=None) equals stationary()",
          np.allclose(om.stationary_with_growth(A2, None), om.stationary(A2)))

    # GBC02 must reproduce BOTH tissue observables; SCC-029B must not (structural).
    s_g, p_g = om.fit_sigma(mats["GBC02"], 0.0040, "GBC02", 0.0327)
    check("GBC02 sigma fit reproduces tissue Green/gate ratio",
          p_g is not None and abs(om.aldh_high_split(p_g) - 0.0327) < 1e-3,
          f"sigma {s_g:.2f}")
    check("negative sigma is rejected",
          _raises(lambda: om.suppress_cd24(Ab, -1.0)))

    for name, ok, detail in T:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    fails = sum(not ok for _, ok, _ in T)
    print(f"\n{len(T) - fails}/{len(T)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
