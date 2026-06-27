"""
SYNTHETIC VALIDATION of the RMT effective-rank diagnostic (Priority-A #1).

Why: the RMT/participation-ratio procedure is the central methodological claim of
the paper. A reviewer can object that we never CALIBRATED it -- i.e. that we don't
know its operating characteristics on data with the statistical idiosyncrasies of a
docking score matrix (positive-score clipping/zero-inflation, heavy tails, a single
strong size/lipophilicity confounder loading on every column, molecule clustering,
unequal column scales). This script generates synthetic matrices with KNOWN latent
structure and measures whether the EXACT estimators used in the paper recover it.

Estimators mirror analysis/rmt_atlas.py & analysis/rmt_nulls.py 1:1:
  - standardize columns (z-score, ddof=1); C = Z^T Z/(N-1); eigenvalues desc
  - Marchenko-Pastur edge lambda_+ = (1+sqrt(q))^2, q = P/N
  - participation-ratio effective rank PR = (sum lambda)^2 / sum(lambda^2)
  - Shannon entropy rank  exp(-sum p ln p), p = lambda/sum(lambda)
  - Horn's parallel analysis: permute each column independently, per-rank 95th pct
  - retention rule = leading-consecutive (Horn 1965): count eigenvalues above the
    null FROM THE TOP, stop at the first that falls below. (On the real docking panel
    this coincides with the 'sum-above' count used in rmt_nulls.py because the signal
    is top-concentrated; we report both so the equivalence is checkable.)

Data-generating model for a docking-LIKE score matrix
  X = signal(k factors) + g * confounder(rank-1 general-binding axis) + noise
  then optional: clip positive scores to 0 (zero-inflation), unequal column scales,
  molecule clustering (cluster-correlated latent factors -> pseudo-replication).

Four calibration questions -> the 4-panel figure rmt_synthetic_validation.png
  A. recovered #modes vs TRUE latent rank k (0,1,2,4,8) + a confounder-ONLY scenario
     (k_factor=0, one strong confounder spanning all P columns): must read ~1 mode,
     NOT P -- the diagnostic must not mistake one confounder for many targets.
  B. false-positive rate at k=0 across {Gaussian, heavy-tail t3, clip, scale-het}:
     MP edge vs parallel analysis. Shows why the paper relies on parallel analysis.
  C. statistical power to detect ONE weak factor vs SNR, for N in {300, 1500}.
  D. coverage of the bootstrap 95% CI for effective rank, naive vs cluster bootstrap,
     with and without molecule clustering (pseudo-replication).

Perf: thousands of TINY eigendecompositions -> force single-thread BLAS (below) and
parallelize replicates across processes.

Run:
  ~/miniconda3/envs/toxic_agent_conda_env/bin/python analysis/rmt_synthetic_validation.py [--smoke]
"""
import os, sys, json, argparse, warnings
warnings.filterwarnings("ignore")
# Single-threaded BLAS: multi-threaded LAPACK adds thread-barrier overhead that
# dominates for tiny matrices. One thread per process is far faster; we get
# parallelism by spreading replicates over processes. Must precede numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                 # for paperstyle
OUTD = HERE
FIGD = HERE.parent / "figures"


# ----------------------------------------------------------------------------- #
#  ESTIMATORS  (identical to rmt_atlas.py / rmt_nulls.py)
# ----------------------------------------------------------------------------- #
def stand(X):
    mu = X.mean(0); sd = X.std(0, ddof=1); sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def spectrum(X):
    """Eigenvalues (desc) of the correlation matrix of X (N x P), standardized."""
    Z = stand(X)
    N = Z.shape[0]
    C = (Z.T @ Z) / (N - 1)
    return np.linalg.eigvalsh(C)[::-1]


def eff_rank(ev):
    ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def entropy_rank(ev):
    ev = np.clip(ev, 1e-300, None)
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def mp_edge(N, P):
    q = P / N
    return (1.0 + np.sqrt(q)) ** 2


def n_leading_above(ev, thr):
    """Leading-consecutive retention: count eigenvalues above threshold from the top,
    stopping at the first failure. thr is scalar (MP) or per-rank array (PA)."""
    arr = np.full_like(ev, thr) if np.ndim(thr) == 0 else np.asarray(thr, float)
    cnt = 0
    for i in range(len(ev)):
        if ev[i] > arr[i]:
            cnt += 1
        else:
            break
    return cnt


def col_perm_null_thresh(X, n_perm, rng):
    """Horn parallel analysis: per-rank 95th-pct eigenvalue under independent column
    permutation. Permuting rows within a column leaves its mean/std unchanged, so we
    standardize ONCE up front (low memory, single-threaded friendly)."""
    N, P = X.shape
    Z = stand(X)
    tops = np.empty((n_perm, P))
    for r in range(n_perm):
        order = np.argsort(rng.random((N, P)), axis=0)
        Zp = np.take_along_axis(Z, order, axis=0)
        C = (Zp.T @ Zp) / (N - 1)
        tops[r] = np.linalg.eigvalsh(C)[::-1]
    return np.percentile(tops, 95, axis=0)


def diagnose(X, n_perm=200, rng=None, do_pa=True):
    """Full diagnostic on one matrix. Returns recovered counts + continuous ranks."""
    if rng is None:
        rng = np.random.default_rng(0)
    N, P = X.shape
    ev = spectrum(X)
    lam_plus = mp_edge(N, P)
    out = {
        "eff_rank": eff_rank(ev),
        "entropy_rank": entropy_rank(ev),
        "pc1_frac": float(ev[0] / ev.sum()),
        "n_above_MP_sum": int((ev > lam_plus).sum()),
        "n_modes_MP": n_leading_above(ev, lam_plus),
    }
    if do_pa:
        thr = col_perm_null_thresh(X, n_perm, rng)
        out["n_above_PA_sum"] = int((ev > thr).sum())
        out["n_modes_PA"] = n_leading_above(ev, thr)
    return out


# ----------------------------------------------------------------------------- #
#  DATA GENERATOR  (docking-like score matrix with known structure)
# ----------------------------------------------------------------------------- #
def _noise(N, P, dist, rng):
    if dist == "gauss":
        return rng.standard_normal((N, P))
    if dist == "t3":                       # heavy-tailed
        return rng.standard_t(3, size=(N, P))
    if dist == "lognorm":                  # skewed
        z = rng.standard_normal((N, P))
        e = np.exp(0.7 * z)
        return (e - e.mean()) / e.std()
    raise ValueError(dist)


def gen(N, P, k, snr=1.0, dist="gauss", confounder=0.0, clip=False,
        scale_het=False, n_clusters=0, load_frac=0.4, rng=None):
    """
    Generate an N x P docking-LIKE matrix with KNOWN structure.

    k           number of INDEPENDENT target-resolved latent factors.
    snr         per-column signal std / noise std for the k-factor part.
    confounder  strength of a single rank-1 general-binding axis on EVERY column
                with all-positive weights (size/lipophilicity surrogate).
    clip        if True, clip positive scores to 0 (docking zero-inflation).
    scale_het   if True, multiply columns by lognormal scales (unequal Vina scale).
    n_clusters  if >0, latent factors are CLUSTER-CORRELATED (rows within a Butina-
                like cluster share factor scores) while measurement noise stays iid
                -> pseudo-replication WITHOUT changing signal strength.
    load_frac   fraction of columns each factor loads on.
    """
    rng = rng or np.random.default_rng(0)
    clustered = bool(n_clusters and n_clusters > 0)
    lab = rng.integers(0, n_clusters, N) if clustered else np.arange(N)

    def latent(cols):
        if clustered:
            rho = 0.9
            base = rng.standard_normal((n_clusters, cols))
            return rho * base[lab] + np.sqrt(1 - rho ** 2) * rng.standard_normal((N, cols))
        return rng.standard_normal((N, cols))

    sig = np.zeros((N, P))
    if k > 0:
        F = latent(k)
        L = np.zeros((P, k))
        for f in range(k):
            cols = rng.random(P) < load_frac
            if cols.sum() < 2:
                cols[rng.choice(P, 2, replace=False)] = True
            L[cols, f] = rng.standard_normal(cols.sum())
        sig = F @ L.T
        s = sig.std(0); s[s < 1e-9] = 1.0
        sig = sig / s * snr                              # per-column signal std == snr

    if confounder > 0:
        c = latent(1)[:, 0]
        w = 0.5 + rng.random(P)                          # all-positive target loadings
        sig = sig + confounder * np.outer(c, w)

    X = sig + _noise(N, P, dist, rng)                    # measurement noise iid per row
    if scale_het:
        X = X * np.exp(0.8 * rng.standard_normal(P))     # unequal column scales
    if clip:
        X = np.minimum(X, 0.0)                            # positive scores -> 0
    return X, lab


def _bootstrap_effrank(X, lab, n_boot, by_cluster, rng):
    """Bootstrap replicates of eff-rank. by_cluster=True resamples whole clusters."""
    N = X.shape[0]
    be = np.empty(n_boot)
    if by_cluster:
        clusters = [np.where(lab == c)[0] for c in np.unique(lab)]
        nc = len(clusters)
    for b in range(n_boot):
        if by_cluster:
            idx = np.concatenate([clusters[p] for p in rng.integers(0, nc, nc)])
        else:
            idx = rng.integers(0, N, N)
        be[b] = eff_rank(spectrum(X[idx]))
    return be


# ----------------------------------------------------------------------------- #
#  PARALLEL WORKERS  (module-level so they pickle for ProcessPoolExecutor)
# ----------------------------------------------------------------------------- #
def _w_diag(job):
    """Generate one matrix, diagnose it. job=(tag, gen_kwargs, seed_g, seed_d, nperm)."""
    tag, gkw, seed_g, seed_d, nperm = job
    X, _ = gen(rng=np.random.default_rng(seed_g), **gkw)
    d = diagnose(X, n_perm=nperm, rng=np.random.default_rng(seed_d))
    return (tag, d["eff_rank"], int(d["n_modes_PA"]), int(d["n_modes_MP"]))


def _w_cov(job):
    """Bootstrap-honesty worker. job=(kind, gen_kwargs, seed_g, nboot, seed_b, target).
    Returns the naive (and, if clustered, cluster) bootstrap SD and 95%-CI coverage
    of the finite-N target eff-rank."""
    kind, gkw, seed_g, nboot, seed_b, target = job
    X, lab = gen(rng=np.random.default_rng(seed_g), **gkw)
    be_n = _bootstrap_effrank(X, lab, nboot, False, np.random.default_rng(seed_b))
    n_sd = float(be_n.std())
    n_cov = bool(np.percentile(be_n, 2.5) <= target <= np.percentile(be_n, 97.5))
    if kind == "iid":
        return ("iid", n_sd, n_cov, None, None)
    be_c = _bootstrap_effrank(X, lab, nboot, True, np.random.default_rng(seed_b + 1))
    c_sd = float(be_c.std())
    c_cov = bool(np.percentile(be_c, 2.5) <= target <= np.percentile(be_c, 97.5))
    return ("clu", n_sd, n_cov, c_sd, c_cov)


def _agg(results):
    """Group _w_diag results by tag -> arrays of (eff, nmodes_PA, nmodes_MP)."""
    g = {}
    for tag, eff, nmpa, nmmp in results:
        d = g.setdefault(tag, {"eff": [], "pa": [], "mp": []})
        d["eff"].append(eff); d["pa"].append(nmpa); d["mp"].append(nmmp)
    return g


# ----------------------------------------------------------------------------- #
#  EXPERIMENTS
# ----------------------------------------------------------------------------- #
def exp_rank_recovery(cfg, pool):
    N, P, nrep, nperm = cfg["N"], cfg["P"], cfg["nrep"], cfg["nperm"]
    ks = [0, 1, 2, 4, 8]
    jobs = []
    for k in ks:
        for r in range(nrep):
            gkw = dict(N=N, P=P, k=k, snr=1.4, dist="gauss", load_frac=0.4)
            jobs.append((f"k={k}", gkw, 1000 + 7 * r + k, 9000 + r, nperm))
    for r in range(nrep):
        gkw = dict(N=N, P=P, k=0, confounder=2.5, dist="gauss")
        jobs.append(("confounder_only", gkw, 2000 + r, 9500 + r, nperm))
    g = _agg(pool.map(_w_diag, jobs, chunksize=2))
    res = {}
    for k in ks:
        d = g[f"k={k}"]
        res[f"k={k}"] = {"eff_mean": float(np.mean(d["eff"])), "eff_sd": float(np.std(d["eff"])),
                         "nmodes_mean": float(np.mean(d["pa"])), "nmodes_sd": float(np.std(d["pa"]))}
    d = g["confounder_only"]
    res["confounder_only"] = {"eff_mean": float(np.mean(d["eff"])), "eff_sd": float(np.std(d["eff"])),
                              "nmodes_mean": float(np.mean(d["pa"])), "nmodes_sd": float(np.std(d["pa"])),
                              "P": P, "note": "k_factor=0 + one strong confounder; must be ~1, not P"}
    return res


def exp_false_positive(cfg, pool):
    N, P, nrep, nperm = cfg["N"], cfg["P"], cfg["nrep_fpr"], cfg["nperm"]
    conds = [
        ("Gaussian",        dict(dist="gauss")),
        ("heavy-tail t3",   dict(dist="t3")),
        ("clip>0->0",       dict(dist="gauss", clip=True)),
        ("unequal scale",   dict(dist="gauss", scale_het=True)),
        ("t3 + clip",       dict(dist="t3", clip=True)),
    ]
    jobs = []
    for name, kw in conds:
        for r in range(nrep):
            gkw = dict(N=N, P=P, k=0, **kw)
            jobs.append((name, gkw, 3000 + 13 * r, 9700 + r, nperm))
    g = _agg(pool.map(_w_diag, jobs, chunksize=4))
    res = {}
    for name, _ in conds:
        d = g[name]
        res[name] = {"FPR_MP": float(np.mean(np.array(d["mp"]) >= 1)),
                     "FPR_PA": float(np.mean(np.array(d["pa"]) >= 1))}
    return res


def exp_power(cfg, pool):
    P, nrep, nperm = cfg["P"], cfg["nrep_pow"], cfg["nperm"]
    snrs = cfg["snrs"]
    jobs = []
    for N in [300, 1500]:
        for snr in snrs:
            for r in range(nrep):
                gkw = dict(N=N, P=P, k=1, snr=snr, dist="gauss", load_frac=0.3)
                jobs.append((f"N={N}|{snr}", gkw, 4000 + 17 * r + int(1000 * snr), 9800 + r, nperm))
    g = _agg(pool.map(_w_diag, jobs, chunksize=4))
    res = {}
    for N in [300, 1500]:
        powr = [float(np.mean(np.array(g[f"N={N}|{snr}"]["pa"]) >= 1)) for snr in snrs]
        res[f"N={N}"] = {"snr": list(snrs), "power": powr}
    return res


def exp_coverage(cfg, pool):
    P, nrep, nboot, M = cfg["P"], cfg["nrep_cov"], cfg["nboot"], cfg["nmc_cov"]
    N = 2000
    CPC = 20                                  # molecules per cluster
    # Generating regime matches the REAL docking panel: ONE dominant, well-separated
    # general-binding axis (confounder) -> eff-rank ~2, PC1-dominated. This matters:
    # bootstrap of eigenvalue functionals is consistent only for WELL-SEPARATED
    # eigenvalues (Beran-Srivastava); the real panel sits in that regime, so we
    # calibrate there. The estimand is E[sample eff-rank at N] (Monte-Carlo mean),
    # which removes finite-sample bias and isolates the VARIANCE question this panel
    # is about: does the bootstrap capture sampling variance under clustering?
    IID = dict(N=N, P=P, k=0, confounder=2.0, dist="gauss")
    CLU = dict(N=N, P=P, k=0, confounder=2.0, dist="gauss", n_clusters=N // CPC)
    est_iid = np.array([eff_rank(spectrum(gen(rng=np.random.default_rng(700000 + i), **IID)[0]))
                        for i in range(M)])
    est_clu = np.array([eff_rank(spectrum(gen(rng=np.random.default_rng(710000 + i), **CLU)[0]))
                        for i in range(M)])
    target_iid = float(est_iid.mean()); target_clu = float(est_clu.mean())
    true_sd_iid = float(est_iid.std()); true_sd_clu = float(est_clu.std())
    pop = eff_rank(spectrum(gen(40000, P, 0, confounder=2.0, dist="gauss",
                  rng=np.random.default_rng(123))[0]))   # large-N value (for bias context)

    jobs = []
    for r in range(nrep):
        jobs.append(("iid", IID, 5000 + r, nboot, 9900 + r, target_iid))
    for r in range(nrep):
        jobs.append(("clu", CLU, 6000 + r, nboot, 9920 + 2 * r, target_clu))
    out = list(pool.map(_w_cov, jobs, chunksize=2))
    iid = [(n_sd, n_cov) for k, n_sd, n_cov, _, _ in out if k == "iid"]
    clu = [(n_sd, n_cov, c_sd, c_cov) for k, n_sd, n_cov, c_sd, c_cov in out if k == "clu"]
    iid_naive_sd = float(np.mean([s for s, _ in iid]))
    clu_naive_sd = float(np.mean([s for s, _, _, _ in clu]))
    clu_cluster_sd = float(np.mean([s for _, _, s, _ in clu]))
    # Panel statistic: fraction of the TRUE sampling sd that the bootstrap captures
    # (1.0 = honest interval). Eigenvalue-functional bootstrap understates variance;
    # cluster resampling recovers most of it.
    return {"regime": "confounder-dominated (matches real docking panel)",
            "molecules_per_cluster": CPC, "N": N,
            "target_eff_rank_iid_finiteN": target_iid,
            "target_eff_rank_clustered_finiteN": target_clu,
            "population_eff_rank_largeN": float(pop),
            "finite_N_bias_iid": float(pop - target_iid),
            "true_sd_iid": true_sd_iid, "true_sd_clustered": true_sd_clu,
            "iid_naive": {"boot_sd": iid_naive_sd, "captured_frac": iid_naive_sd / true_sd_iid,
                          "coverage": float(np.mean([c for _, c in iid]))},
            "clustered_naive": {"boot_sd": clu_naive_sd, "captured_frac": clu_naive_sd / true_sd_clu,
                                "coverage": float(np.mean([c for _, c, _, _ in clu]))},
            "clustered_cluster": {"boot_sd": clu_cluster_sd, "captured_frac": clu_cluster_sd / true_sd_clu,
                                  "coverage": float(np.mean([c for _, _, _, c in clu]))}}


# ----------------------------------------------------------------------------- #
#  FIGURE
# ----------------------------------------------------------------------------- #
def make_figure(summ, path):
    import paperstyle as ps
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.8))
    axA, axB, axC, axD = axes.ravel()

    # ---- Panel A: recovered #modes vs true k (+ confounder-only) ----
    rr = summ["A_rank_recovery"]
    ks = [0, 1, 2, 4, 8]
    nm = [rr[f"k={k}"]["nmodes_mean"] for k in ks]
    nmsd = [rr[f"k={k}"]["nmodes_sd"] for k in ks]
    eff = [rr[f"k={k}"]["eff_mean"] for k in ks]
    axA.plot([0, 8], [0, 8], "--", color=ps.MUTED, lw=1.1, label="ideal: recovered = true k")
    axA.errorbar(ks, nm, yerr=nmsd, fmt="o-", color=ps.TEAL, capsize=3,
                 label="recovered # modes (parallel analysis)", zorder=3)
    for k, m, e in zip(ks, nm, eff):
        axA.annotate(f"PR {e:.1f}", (k, m), textcoords="offset points",
                     xytext=(6, -13), fontsize=8.5, color=ps.MUTED)
    co = rr["confounder_only"]
    axA.errorbar([1.0], [co["nmodes_mean"]], yerr=[co["nmodes_sd"]], fmt="D", ms=11,
                 color=ps.CLAY, capsize=3, zorder=4, label="1 confounder on all P cols")
    axA.annotate(f"1 confounder on all P={co['P']} cols\n"
                 f"-> {co['nmodes_mean']:.0f} mode (PR {co['eff_mean']:.1f}), not {co['P']}",
                 xy=(1.0, co["nmodes_mean"]), xytext=(0.40, 0.13), textcoords="axes fraction",
                 fontsize=8.6, color=ps.CLAY, va="bottom", ha="left",
                 arrowprops=dict(arrowstyle="-", color=ps.CLAY, lw=0.8))
    axA.set_xlabel("true number of latent factors  k")
    axA.set_ylabel("recovered number of modes")
    ps.polish(axA, title="A · Recovers true rank",
              subtitle="modes track k; one general axis reads as 1 mode")
    axA.legend(loc="upper left", fontsize=8.6)

    # ---- Panel B: FPR at k=0, MP vs PA ----
    fp = summ["B_false_positive"]
    names = list(fp.keys())
    x = np.arange(len(names)); w = 0.38
    mp = [fp[n]["FPR_MP"] for n in names]
    pa = [fp[n]["FPR_PA"] for n in names]
    b1 = axB.bar(x - w / 2, mp, w, color=ps.CLAY, label="MP edge")
    b2 = axB.bar(x + w / 2, pa, w, color=ps.TEAL, label="parallel analysis")
    ps.soft_bars(b1); ps.soft_bars(b2)
    axB.axhline(0.05, color=ps.MUTED, ls=":", lw=1.2, label="nominal 5%")
    axB.set_xticks(x); axB.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    axB.set_ylabel("false-positive rate (>=1 mode at k=0)")
    ps.polish(axB, title="B · Controls false positives",
              subtitle="MP edge over-detects under heavy tails / clipping; PA stays near 5%")
    axB.legend(loc="upper left", fontsize=9)

    # ---- Panel C: power vs SNR ----
    pw = summ["C_power"]
    for N, c, mk in [("N=300", ps.SAND, "s"), ("N=1500", ps.TEAL, "o")]:
        d = pw[N]
        axC.plot(d["snr"], d["power"], mk + "-", color=c, label=N)
    axC.axhline(0.8, color=ps.MUTED, ls=":", lw=1.2, label="80% power")
    axC.set_xlabel("signal-to-noise ratio (per column)")
    axC.set_ylabel("power to detect one weak factor")
    axC.set_ylim(-0.03, 1.03)
    ps.polish(axC, title="C · Power rises with SNR and N",
              subtitle="one genuine factor; parallel-analysis detection")
    axC.legend(loc="lower right", fontsize=9)

    # ---- Panel D: bootstrap honesty (fraction of true sampling sd captured) ----
    cv = summ["D_coverage"]
    labels = ["iid\nnaive boot", "clustered\nnaive boot", "clustered\ncluster boot"]
    vals = [cv["iid_naive"]["captured_frac"],
            cv["clustered_naive"]["captured_frac"],
            cv["clustered_cluster"]["captured_frac"]]
    cov = [cv["iid_naive"]["coverage"], cv["clustered_naive"]["coverage"],
           cv["clustered_cluster"]["coverage"]]
    cols = [ps.CLAY, ps.CLAY, ps.SAGE]
    bb = axD.bar(np.arange(3), vals, 0.6, color=cols)
    ps.soft_bars(bb)
    axD.axhline(1.0, color=ps.MUTED, ls=":", lw=1.3, label="honest (captures true sd)")
    for i, (v, c) in enumerate(zip(vals, cov)):
        ps.annotate_value(axD, i, v, f"{v:.0%}\n(cov {c:.2f})")
    axD.set_xticks(np.arange(3)); axD.set_xticklabels(labels, fontsize=9)
    axD.set_ylabel("fraction of true sampling sd captured")
    axD.set_ylim(0, 1.18)
    ps.polish(axD, title="D · Naive bootstrap understates uncertainty",
              subtitle="row bootstrap captures ~25-30%; cluster bootstrap ~80%")
    axD.legend(loc="upper left", fontsize=9)

    fig.suptitle("Synthetic calibration of the RMT effective-rank diagnostic",
                 x=0.012, ha="left", fontsize=15.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.6, w_pad=2.2)
    fig.savefig(path, dpi=300)
    print("WROTE", path)


# ----------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny/fast run to check correctness")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    if args.smoke:
        cfg = dict(N=800, P=44, nrep=8, nrep_fpr=60, nrep_pow=30, nrep_cov=40,
                   nperm=80, nboot=150, nmc_cov=120, snrs=[0.0, 0.1, 0.2, 0.35, 0.6])
    else:
        cfg = dict(N=2000, P=44, nrep=50, nrep_fpr=250, nrep_pow=80, nrep_cov=200,
                   nperm=150, nboot=300, nmc_cov=300,
                   snrs=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9])

    print(f"[cfg] {'SMOKE' if args.smoke else 'FULL'}  workers={args.workers}  {cfg}", flush=True)
    summ = {"config": cfg, "smoke": bool(args.smoke)}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print("A: rank recovery ...", flush=True)
        summ["A_rank_recovery"] = exp_rank_recovery(cfg, pool)
        print("   ", json.dumps(summ["A_rank_recovery"]), flush=True)
        print("B: false positive ...", flush=True)
        summ["B_false_positive"] = exp_false_positive(cfg, pool)
        print("   ", json.dumps(summ["B_false_positive"]), flush=True)
        print("C: power ...", flush=True)
        summ["C_power"] = exp_power(cfg, pool)
        print("   ", json.dumps(summ["C_power"]), flush=True)
        print("D: coverage ...", flush=True)
        summ["D_coverage"] = exp_coverage(cfg, pool)
        print("   ", json.dumps(summ["D_coverage"]), flush=True)

    out_json = OUTD / ("rmt_synthetic_validation_smoke.json" if args.smoke
                       else "rmt_synthetic_validation_summary.json")
    out_json.write_text(json.dumps(summ, indent=2))
    print("WROTE", out_json, flush=True)

    fig_path = FIGD / ("rmt_synthetic_validation_smoke.png" if args.smoke
                       else "rmt_synthetic_validation.png")
    make_figure(summ, fig_path)


if __name__ == "__main__":
    main()
