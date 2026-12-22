"""
oscc_model.py — a four-state phenotype-transition model of oral squamous cell
carcinoma stem-like cell dynamics.

Job 2 deliverable. Non-spatial by design: space is added only if Stage 4 turns
up spatially resolved measurements worth fitting.

MODEL
-----
Four marker states, defined by the CD24 and ALDH axes on CD44+ cells
(Vipparthi et al. 2022 nomenclature):

    index  name    CD24    ALDH    interpretation
    0      Red     low     high    most potent stem-like
    1      Orange  low     low
    2      Green   high    high    "hybrid" state
    3      Blue    high    low     most differentiated

Composition evolves as a discrete daily map on the simplex:

    p(t+1) = p(t) @ A(theta)            (row-stochastic A, rows = FROM)

A is built from the PUBLISHED transition matrix (Vipparthi Fig 3A, read by
arrowhead) plus a de-differentiation flux that the published matrix omits.
The published matrices have no CD24-high -> CD24-low edge, which makes them
ABSORBING: the CD24-low compartment goes extinct even though the same paper
reports it stably maintained under continuous passage.

Two de-differentiation parameterizations are provided, because the choice
changes the fitted rate and is not determined by the data:

    "mirror"  (default, recommended)
        Green -> Red  and  Blue -> Orange, each at rate eps.
        Rationale: the published CD24-axis forward edges (Red->Green,
        Orange->Blue) are ALDH-preserving, so their reverses should be too.
        This makes A symmetric in structure with respect to the CD24 axis.

    "to_red"
        Green -> Red  and  Blue -> Red, each at rate eps.
        The variant used in the first-pass analysis. Routes all
        de-differentiation into the most potent state, so it needs a smaller
        eps to sustain the CD24-low compartment and should be read as a
        lower bound on the required flux.

Flux is taken out of the donor row's self-loop, then rows are renormalized.

DRUG CONDITIONING
-----------------
Cisplatin exposure changes the ALDH-axis rates (Vipparthi Fig 3F, SCC-070
CD24+ cells). Untreated: Green->Blue 0.20, Blue->Green 0.01. After cisplatin:
Green->Blue 0.01, Blue->Green 0.05 — a reversal of net flux direction, from
+0.19/day toward Blue to -0.04/day toward Green.

NOTE ON A PUBLISHED ROW THAT DOES NOT SUM TO ONE: the cisplatin Green row is
0.90 self + 0.01 out = 0.91. The 0.09 deficit is left EXPLICIT in
`row_deficit` rather than silently normalized; under a cytotoxic drug it
plausibly represents loss (death) of the Green compartment, which is not a
transition. Set `renormalize=True` to force stochasticity instead.

WHAT IS FITTED VS WHAT IS READ
------------------------------
read from publication : the 4x4 transition matrices; observed steady-state
                        composition; cisplatin sub-matrix; ALDH-high gate
                        sizes; ELDA sphere-forming frequencies
fitted (1 parameter)  : eps, the de-differentiation rate, per cell line,
                        by matching the observed steady-state composition
assumed               : equal proliferation across states (the CellTrans
                        inference assumption). `growth` exposes this.

Author-facing note: every rate here is per DAY, and the published matrices
were read from figure arrowheads. Direction is the fragile part — see
README_value_validation.md step 5.
"""

from __future__ import annotations
import numpy as np

STATES = ["Red", "Orange", "Green", "Blue"]
IDX = {s: i for i, s in enumerate(STATES)}
CD24_LOW = [IDX["Red"], IDX["Orange"]]
CD24_HIGH = [IDX["Green"], IDX["Blue"]]
ALDH_HIGH = [IDX["Red"], IDX["Green"]]
ALDH_LOW = [IDX["Orange"], IDX["Blue"]]

# Reverse-edge maps: donor state -> recipient state
DEDIFF_EDGES = {
    "mirror": {IDX["Green"]: IDX["Red"], IDX["Blue"]: IDX["Orange"]},
    "to_red": {IDX["Green"]: IDX["Red"], IDX["Blue"]: IDX["Red"]},
}

DETECTION_FLOOR = 0.01   # per day; Vipparthi Fig 3 legend


# ---------------------------------------------------------------- validation
def check_matrix(A, tol=1e-9):
    """Report per-row deficits of a published matrix.

    Published figures are rounded to two decimals, so rows need not sum to
    exactly 1. Known case: GBC02's Orange row is 0.91 self + 0.08 to Blue =
    0.99 as printed (Vipparthi Fig 3A(i)); the missing 0.01 is rounding, not a
    hidden edge — the figure legend states that absent arrows mean < 0.01.

    Returns {"row_sums", "deficits", "max_abs_deficit", "stochastic"}. The
    model functions renormalize, so a deficit of this size is harmless; a large
    one means the matrix was misread.
    """
    A = np.asarray(A, dtype=float)
    s = A.sum(axis=1)
    d = 1.0 - s
    return dict(row_sums=s, deficits=d, max_abs_deficit=float(np.abs(d).max()),
                stochastic=bool(np.abs(d).max() <= tol))


# ---------------------------------------------------------------- construction
def augment(A_pub, eps, scheme="mirror"):
    """Add de-differentiation flux eps to a published transition matrix.

    Parameters
    ----------
    A_pub : (4,4) array, rows = FROM, row-stochastic
    eps   : per-day rate on each reverse edge
    scheme: "mirror" | "to_red"

    Returns row-stochastic (4,4) array. Input rows need not sum to exactly 1
    (published figures are rounded — see check_matrix); the output is
    renormalized, so eps=0 returns the ROW-NORMALIZED published matrix rather
    than a bit-identical copy.
    """
    A = np.asarray(A_pub, dtype=float).copy()
    if A.shape != (4, 4):
        raise ValueError(f"expected 4x4, got {A.shape}")
    if np.abs(1.0 - A.sum(axis=1)).max() > 0.05:
        raise ValueError("row sums deviate from 1 by >0.05 — matrix likely misread; "
                         "run check_matrix() to inspect")
    for donor, recip in DEDIFF_EDGES[scheme].items():
        take = min(eps, A[donor, donor])      # cannot remove more than the self-loop
        A[donor, recip] += take
        A[donor, donor] -= take
    A = np.clip(A, 0.0, None)
    return A / A.sum(axis=1, keepdims=True)


def stationary(A):
    """Stationary composition of a row-stochastic matrix (left eigenvector).

    The eigenvector's SIGN is arbitrary — numpy may return an all-negative
    vector for the same matrix. Orient it before clipping, or clipping silently
    zeroes the whole vector and the normalization yields NaN.
    """
    w, v = np.linalg.eig(np.asarray(A, dtype=float).T)
    p = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    if p[np.argmax(np.abs(p))] < 0:      # orient toward the positive orthant
        p = -p
    p = np.clip(p, 0.0, None)
    tot = p.sum()
    if tot <= 0:
        raise ValueError("degenerate stationary vector; matrix may be reducible")
    return p / tot


def evolve(A, p0, days, growth=None):
    """Propagate composition for `days` steps.

    growth : optional length-4 per-day multiplicative growth advantage. None
             means equal proliferation (the CellTrans inference assumption).

    Returns (days+1, 4) array of compositions.
    """
    A = np.asarray(A, dtype=float)
    p = np.asarray(p0, dtype=float).copy()
    p = p / p.sum()
    out = [p.copy()]
    g = None if growth is None else np.asarray(growth, dtype=float)
    for _ in range(int(days)):
        p = (p * g) if g is not None else p
        p = p @ A
        p = p / p.sum()
        out.append(p.copy())
    return np.array(out)


# ------------------------------------------------------------------- calibration
def required_eps(A_pub, p_obs, scheme="mirror", target="cd24_low",
                 lo=1e-6, hi=0.9, tol=1e-9):
    """Smallest eps whose stationary composition reproduces the observed target.

    target : "cd24_low"  match total CD24-low fraction (Red+Orange)
             "red"       match the Red fraction alone

    Returns (eps, stationary_composition) or (nan, None) if unattainable
    anywhere in [lo, hi] — which is itself a reportable result.
    """
    p_obs = np.asarray(p_obs, dtype=float)
    want = p_obs[CD24_LOW].sum() if target == "cd24_low" else p_obs[IDX["Red"]]

    def gap(e):
        p = stationary(augment(A_pub, e, scheme))
        got = p[CD24_LOW].sum() if target == "cd24_low" else p[IDX["Red"]]
        return got - want

    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        # no sign change: the target is unreachable for any eps in [lo, hi]
        return float("nan"), None
    a, b = lo, hi
    ga = g_lo
    for _ in range(300):
        m = 0.5 * (a + b)
        gm = gap(m)
        if ga * gm <= 0:
            b = m
        else:
            a, ga = m, gm
        if b - a < tol:
            break
    e = 0.5 * (a + b)
    return e, stationary(augment(A_pub, e, scheme))


def extinction_time(A_pub, p0, frac=0.5, compartment=CD24_LOW, max_days=4000):
    """Days for `compartment` to fall to `frac` of its initial share."""
    tr = evolve(A_pub, p0, max_days)
    series = tr[:, compartment].sum(axis=1)
    thresh = series[0] * frac
    below = np.where(series < thresh)[0]
    return int(below[0]) if len(below) else None


# ----------------------------------------------------------------- drug response
def apply_cisplatin(A, cis_sub, renormalize=False):
    """Overwrite the Green/Blue (ALDH-axis) block with drug-conditional rates.

    cis_sub : (2,2) array over [Green, Blue], rows = FROM.
    Returns (A_drug, row_deficit) where row_deficit[i] is 1 - rowsum before any
    renormalization: a nonzero value is compartment loss, not a transition.
    """
    A = np.asarray(A, dtype=float).copy()
    gb = [IDX["Green"], IDX["Blue"]]
    for a, i in enumerate(gb):
        A[i, :] = 0.0
        for b, j in enumerate(gb):
            A[i, j] = cis_sub[a, b]
    deficit = 1.0 - A.sum(axis=1)
    if renormalize:
        A = A / A.sum(axis=1, keepdims=True)
    return A, deficit


# =============================================================================
# v2 MECHANISMS
# =============================================================================
# v1 fitted one parameter (eps) and reproduced cell-line composition and drug
# response, but over-predicted patient-tumour CSC content by 10-20x. No value of
# eps closes that gap (it would need 0.52-0.90/day, 50-90x the detection floor),
# so v2 adds the two mechanisms v1 left out. Neither is spatial.
#
# MECHANISM 1 — state-dependent proliferation (MEASURED, not fitted).
#   v1's docstring called equal proliferation an "assumption". That was wrong:
#   Vipparthi Fig 1E measures it with a 4-day CellTrace-Violet dye-dilution
#   assay. The TEXT says no significant differences, but the FIGURE reports
#   Green vs Blue at p = 0.001 (GBC02) and p = 0.02 (SCC-029B) — Green, the
#   hybrid state, is the slowest proliferator in both lines. Digitized 4-day
#   proliferation indices, converted to per-day growth by index**(1/4):
#
#     line      Red     Orange  Green   Blue
#     GBC02     1.7546  1.8168  1.6525  1.8814   (index 9.48/10.90/7.46/12.53)
#     SCC-029B  2.4888  2.5322  2.3723  2.5583   (index 38.37/41.12/31.67/42.83)
#
#   Green is 12.2% (GBC02) and 7.3% (SCC-029B) slower per day than Blue. Small
#   per-day differences compound: over a 100-day tumour history a 12% per-day
#   deficit is a large depletion of the hybrid compartment.
#
# MECHANISM 2 — microenvironmental suppression of CD24 acquisition
#   (FITTED, one parameter). Diagnosing WHICH axis the culture-tissue gap lies
#   on was the substantive step in building v2, and the first attempt got it
#   wrong. Suppressing the ALDH axis shrinks the ALDH-high gate ~7-fold but
#   barely moves the Green share WITHIN it (28.6% -> 33.2%), because it
#   suppresses Red and Green together.
#
#   Reading the tissue data the other way round settles it. Green is 0.2-17.3%
#   of the ALDH-high gate in patient tumours, so Red is 82.7-99.8% of it. In
#   culture Red is only 37.5-56.2%. The in-vivo ALDH-high compartment is
#   overwhelmingly CD24-LOW; culture is roughly half hybrid. The discrepancy is
#   therefore on the CD24 axis: what tissue suppresses is the ACQUISITION of
#   CD24, not ALDH activity.
#
#   `sigma` scales CD24-low -> CD24-high flux by 1/(1 + sigma) and the reverse
#   (de-differentiation) flux by (1 + sigma). Mechanistically this reads as the
#   niche restraining the transition into hybrid states — consistent with the
#   source group's own later finding that stromal CAF signalling drives oral
#   cancer cells toward embryonic-like states in vivo, i.e. that the culture
#   environment lacks a constraint the tumour applies.
#
# The two are distinguishable in principle: proliferation asymmetry is measured
# independently and is NOT fitted, so it cannot absorb the tissue discrepancy.
# Whatever remains after applying measured growth is what sigma must explain.

GROWTH_PER_DAY = {
    "GBC02":   {"Red": 1.7546, "Orange": 1.8168, "Green": 1.6525, "Blue": 1.8814},
    "SCC029B": {"Red": 2.4888, "Orange": 2.5322, "Green": 2.3723, "Blue": 2.5583},
}
PROLIF_INDEX_4D = {
    "GBC02":   {"Red": 9.48, "Orange": 10.90, "Green": 7.46, "Blue": 12.53},
    "SCC029B": {"Red": 38.37, "Orange": 41.12, "Green": 31.67, "Blue": 42.83},
}


def growth_vector(line, relative=True):
    """Per-day growth multipliers as a length-4 array in STATES order.

    relative=True rescales to mean 1, isolating differential growth from
    absolute expansion (composition dynamics depend only on the ratios).
    Raises KeyError for lines with no published proliferation measurement —
    SCC-070 was not assayed in Fig 1E, so it has no growth vector.
    """
    g = np.array([GROWTH_PER_DAY[line][s] for s in STATES], dtype=float)
    return g / g.mean() if relative else g


def suppress_cd24(A, sigma):
    """Microenvironmental suppression of CD24 acquisition (the v2 mechanism).

    Scales CD24-low -> CD24-high flux by 1/(1 + sigma) and CD24-high ->
    CD24-low flux by (1 + sigma), then renormalizes. sigma = 0 recovers `A`;
    sigma > 0 shifts the steady state toward CD24-low, which is the direction
    patient tissue differs from culture.

    Off-diagonal entries only — self-loops absorb the difference through
    renormalization, so the operator stays a valid transition matrix.
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    A = np.asarray(A, dtype=float).copy()
    f = 1.0 + float(sigma)
    for i in CD24_LOW:
        for j in CD24_HIGH:
            A[i, j] /= f
    for i in CD24_HIGH:
        for j in CD24_LOW:
            A[i, j] *= f
    A = np.clip(A, 0.0, None)
    return A / A.sum(axis=1, keepdims=True)


# Backwards-compatible alias: the first v2 draft suppressed the ALDH axis. That
# was diagnosed as the wrong axis (see MECHANISM 2 above); kept only so older
# calibration files remain readable.
def suppress_stemness(A, sigma):
    """Deprecated: suppresses the ALDH axis. Use suppress_cd24."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    A = np.asarray(A, dtype=float).copy()
    f = 1.0 + float(sigma)
    for i in ALDH_HIGH:
        for j in ALDH_LOW:
            A[i, j] *= f
        for j in ALDH_HIGH:
            A[i, j] /= f
    A = np.clip(A, 0.0, None)
    return A / A.sum(axis=1, keepdims=True)


def build_v2(A_pub, eps, line=None, sigma=0.0, scheme="to_red", use_growth=True):
    """Assemble the v2 operator and its growth vector.

    Returns (A, growth) where `growth` is None when growth is disabled or the
    line has no published proliferation data. Feed both to `evolve` or
    `stationary_with_growth`.
    """
    A = augment(A_pub, eps, scheme)
    if sigma:
        A = suppress_cd24(A, sigma)
    g = None
    if use_growth and line is not None and line in GROWTH_PER_DAY:
        g = growth_vector(line, relative=True)
    return A, g


def stationary_with_growth(A, growth=None, iters=20000, tol=1e-14):
    """Fixed point of the growth-then-transition map, by power iteration.

    With differential growth the dynamics are nonlinear on the simplex (growth
    reweights, then renormalization divides by a state-dependent total), so the
    eigenvector shortcut does not apply — iterate instead.
    """
    if growth is None:
        return stationary(A)
    A = np.asarray(A, dtype=float)
    g = np.asarray(growth, dtype=float)
    p = np.full(len(STATES), 1.0 / len(STATES))
    for _ in range(int(iters)):
        q = p * g
        q = q / q.sum()
        q = q @ A
        q = q / q.sum()
        if np.abs(q - p).max() < tol:
            return q
        p = q
    return p


def fit_sigma(A_pub, eps, line, target_within, scheme="to_red",
              use_growth=True, hi=200.0, tol=1e-10):
    """Smallest sigma reproducing an observed Green/ALDH-high ratio.

    target_within : Green as a FRACTION of the ALDH-high gate (e.g. patient
                    tissue median 0.033).
    Returns (sigma, stationary_composition), or (nan, None) if unreachable.
    """
    def within(s):
        A, g = build_v2(A_pub, eps, line, s, scheme, use_growth)
        return aldh_high_split(stationary_with_growth(A, g))

    lo = 0.0
    if within(lo) < target_within:
        return 0.0, None           # already below target without suppression
    if within(hi) > target_within:
        return float("nan"), None  # unreachable even at extreme suppression
    a, b = lo, hi
    for _ in range(300):
        m = 0.5 * (a + b)
        if within(m) > target_within:
            a = m
        else:
            b = m
        if b - a < tol:
            break
    s = 0.5 * (a + b)
    A, g = build_v2(A_pub, eps, line, s, scheme, use_growth)
    return s, stationary_with_growth(A, g)


# ------------------------------------------------------------------- observables
def aldh_high_split(p):
    """Green as a share of the ALDH-high gate — the quantity the patient
    supplement's panel (v) actually measures."""
    tot = p[ALDH_HIGH].sum()
    return float(p[IDX["Green"]] / tot) if tot > 0 else float("nan")


def csc_pct_of_tumour(p, aldh_high_pct_of_tumour):
    """Green (CD24-high/ALDH-high) as a percentage of all tumour cells.

    Reproduces the denominator correction: the flow panel reports Green as a
    fraction of the ALDH-high gate, so the tumour-level number is
        gate size  x  (Green / ALDH-high).
    """
    return float(aldh_high_pct_of_tumour * aldh_high_split(p))


def sphere_forming_fraction(p, elda_by_state):
    """Population-level sphere-forming frequency: composition-weighted mean of
    the per-state ELDA frequencies. Predicts a bulk limiting-dilution assay
    from sorted-subpopulation measurements — a testable Stage 4 quantity."""
    w = np.asarray([elda_by_state.get(s, np.nan) for s in STATES], dtype=float)
    m = ~np.isnan(w)
    return float((np.asarray(p)[m] * w[m]).sum() / np.asarray(p)[m].sum())


# --------------------------------------------------------------------- reporting
def summarize(A_pub, p_obs, scheme="mirror"):
    """One-line diagnosis of a published matrix plus its calibrated repair."""
    p_pub = stationary(A_pub)
    e, p_fit = required_eps(A_pub, p_obs, scheme)
    return dict(
        scheme=scheme,
        cd24_low_observed=float(np.asarray(p_obs)[CD24_LOW].sum()),
        cd24_low_stationary_published=float(p_pub[CD24_LOW].sum()),
        halflife_days=extinction_time(A_pub, p_obs, 0.5),
        eps_required=e,
        eps_vs_detection_floor=(e / DETECTION_FLOOR if e == e else float("nan")),
        cd24_low_stationary_fitted=(None if p_fit is None
                                    else float(p_fit[CD24_LOW].sum())),
    )
