"""
On-site energy of the kappa -> 0 steady state of the driven, leaky spin-cavity model.

Model in the displaced frame (Eq. A3), hbar = 1:
    H'  = H0 + h_x H1 + Gamma H1 (b + b^dag) + omega b^dag b
    H0  = sum_j ( J sz_j sz_{j+1} + mu_j sz_j ),   periodic BC,   mu_j ~ U[-mu, mu]
    H1  = sum_j sx_j
    h_x = -8 Omega_d omega Gamma / (kappa^2 + 4 omega^2)    (= -2 Omega_d Gamma / omega at kappa = 0)

Steady state for kappa -> 0 (Appendix C):
    rho_ss = sum_m c_m |m><m|,   sum_n A_mn c_n = 0,   sum_m c_m = 1
    A_mn   = |<m|b|n>|^2 - delta_mn <m|b^dag b|m>          (overall factor kappa dropped)

On-site energy (symmetric split of each bond):
    e_i = mu_i <sz_i> + (J/2)(<sz_{i-1} sz_i> + <sz_i sz_{i+1}>) + h_x <sx_i> + Gamma <sx_i (b + b^dag)>
    Exact sum rule:  sum_i e_i + omega <b^dag b> = <H'> = sum_m c_m E_m

Conventions (identical to infinitesmal_SPIN_fluc_dense.py):
    * Tensor ordering (boson) (x) (spin); full basis index k = n * 2^L + s.
    * Spin i is bit i of s. sigma_z: bit 0 -> -1, bit 1 -> +1 (the H0 / "Koki" convention).
      This one convention is used for H0 AND for every measured observable.
    * Realization k uses MT19937(seed = base_seed + k), so realizations match the earlier runs.

Workflow (this file is a library; run it from main_for_energy.py):
    The sweep must be started from a separate script that imports this module, because the
    joblib worker processes need to import it by name (running this file directly as
    __main__ breaks the pickling of the cached operator functions).
    1. run_sweep(...)    -> expensive part; saves per-site expectation values term by term
                            plus diagnostics to one .npz file per L.
    2. load_results(...) -> loads (and optionally concatenates extra realizations).
    3. onsite_energy(...), summarize(...), normalized_energy_variance(...),
       plot_energy_variance(...) -> cheap post-processing; no recomputation needed.
"""

import json
import os
import warnings
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed


# ----------------------------------------------------------------------------
# Disorder and operators
# ----------------------------------------------------------------------------

def sample_disorder(L, mu, seed):
    """mu_j ~ U[-mu, mu], same generator and seed convention as the original code."""
    rng = np.random.Generator(np.random.MT19937(seed))
    return 2 * mu * rng.random(L) - mu


@lru_cache(maxsize=None)
def spin_tables(L):
    """
    Diagonal spin quantities in the 2^L computational basis.
        sz[i, s] = <s|sz_i|s>             (bit 1 -> +1, bit 0 -> -1)
        zz[i, s] = <s|sz_i sz_{i+1}|s>    (periodic, i+1 taken mod L)
    """
    s = np.arange(2**L)
    sz = np.array([2 * ((s >> i) & 1) - 1 for i in range(L)], dtype=float)
    zz = np.array([sz[i] * sz[(i + 1) % L] for i in range(L)])
    return sz, zz


@lru_cache(maxsize=None)
def operators(L, Nb):
    """Sparse operators on the full (boson) (x) (spin) space, cached per (L, Nb)."""
    dim_s = 2**L
    s = np.arange(dim_s)

    b_f = sp.diags(np.sqrt(np.arange(1, Nb, dtype=float)), 1, shape=(Nb, Nb), format="csr")
    x_f = (b_f + b_f.T).tocsr()                     # b + b^dag in Fock space
    I_f = sp.identity(Nb, format="csr")
    I_s = sp.identity(dim_s, format="csr")

    # sx_i: <s ^ (1<<i)| sx_i |s> = 1
    sx_spin = [sp.csr_matrix((np.ones(dim_s), (s ^ (1 << i), s)), shape=(dim_s, dim_s))
               for i in range(L)]
    sx = [sp.kron(I_f, X, format="csr") for X in sx_spin]           # sx_i
    sx_x = [sp.kron(x_f, X, format="csr") for X in sx_spin]         # sx_i (b + b^dag)

    return {
        "b": sp.kron(b_f, I_s, format="csr"),
        "sx": sx,
        "sx_x": sx_x,
        "H1": sum(sx[1:], sx[0]).tocsr(),
        "H1_x": sum(sx_x[1:], sx_x[0]).tocsr(),
        "n_diag": np.repeat(np.arange(Nb, dtype=float), dim_s),     # b^dag b, k = n*2^L + s
    }


def transverse_field(Gamma, Omega_d, omega, kappa=0.0):
    """Static field from the displacement: -8 Omega_d omega Gamma / (kappa^2 + 4 omega^2)."""
    return -8.0 * Omega_d * omega * Gamma / (kappa**2 + 4.0 * omega**2)


def h0_diagonal(J, mu_vec):
    """Diagonal of H0 on the spin space (same terms as H_0 in the original code)."""
    sz, zz = spin_tables(len(mu_vec))
    return J * zz.sum(axis=0) + mu_vec @ sz


def build_Hprime(L, Nb, J, mu_vec, Gamma, Omega_d, omega, kappa=0.0):
    """Dense, real-symmetric H' of Eq. (A3)."""
    ops = operators(L, Nb)
    h_x = transverse_field(Gamma, Omega_d, omega, kappa)
    H = (h_x * ops["H1"] + Gamma * ops["H1_x"]).toarray()
    H[np.diag_indices_from(H)] += np.tile(h0_diagonal(J, mu_vec), Nb) + omega * ops["n_diag"]
    return H, h_x


# ----------------------------------------------------------------------------
# kappa -> 0 steady state (Appendix C)
# ----------------------------------------------------------------------------

def transition_matrix(U, b):
    """
    A_mn = |<m|b|n>|^2 - delta_mn <n|b^dag b|n>.
    The diagonal uses sum_m |<m|b|n>|^2 = <n|b^dag b|n> (completeness of U in the truncated
    space), so every column of A sums to zero exactly (probability conservation).
    """
    B = U.T @ (b @ U)              # B[m, n] = <m|b|n>; U is real because H' is real symmetric
    W = B * B
    return W - np.diag(W.sum(axis=0))


def steady_state(U, b, compute_gap=True):
    """
    Zero mode of A, normalized as populations.

    Because the columns of A sum to zero, its rows are linearly dependent; replacing one row
    by the normalization sum_m c_m = 1 gives a nonsingular system exactly when the zero mode
    is unique. This avoids picking an eigenvector out of a nonsymmetric eigendecomposition.
    If the zero mode is not unique (e.g. Gamma = 0, where every spin configuration is an
    absorbing sector), c is returned as NaN.
    """
    A = transition_matrix(U, b)
    M = A.copy()
    M[0, :] = 1.0
    rhs = np.zeros(A.shape[0])
    rhs[0] = 1.0
    try:
        c = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        c = np.full(A.shape[0], np.nan)

    scale = np.max(np.abs(A))
    diag = {"residual": float(np.max(np.abs(A @ c))) if np.all(np.isfinite(c)) else np.nan}
    if compute_gap:
        lam = np.sort(np.abs(np.linalg.eigvals(A)))
        diag["lam0"] = float(lam[0])   # should be ~1e-13 or smaller
        diag["lam1"] = float(lam[1])   # relaxation gap of A; must be >> lam0 for a unique state
    else:
        diag["lam0"] = diag["lam1"] = np.nan

    # Reject the solution if it is not a valid, unique zero mode (solve() does not always
    # raise for a numerically singular matrix).
    unique = (np.all(np.isfinite(c))
              and diag["residual"] < 1e-8 * scale
              and c.min() > -1e-8
              and not (compute_gap and diag["lam1"] < 1e-12 * scale))
    if not unique:
        c = np.full(A.shape[0], np.nan)
    return c, diag


# ----------------------------------------------------------------------------
# Expectation values and on-site energy terms
# ----------------------------------------------------------------------------

def expect_sparse(rho, O):
    """Tr(rho O) for sparse O, without forming rho @ O."""
    O = O.tocoo()
    return float(np.sum(O.data * rho[O.col, O.row]))


def local_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega):
    """
    Per-site expectation values in rho_ss = U diag(c) U^T, and the four on-site energy terms.
    Diagonal operators (sz, sz sz, b^dag b) only need the populations p_k = rho_kk;
    sx_i and sx_i (b + b^dag) need the full rho_ss.
    """
    ops = operators(L, Nb)
    sz, zz = spin_tables(L)
    dim_s = 2**L

    rho = (U * c) @ U.T                         # rho_kl = sum_m U_km c_m U_lm
    p = np.diag(rho).reshape(Nb, dim_s)         # p[n, s]
    p_spin = p.sum(axis=0)
    p_fock = p.sum(axis=1)

    sz_exp = sz @ p_spin                                            # <sz_i>
    zz_exp = zz @ p_spin                                            # <sz_i sz_{i+1}>
    sx_exp = np.array([expect_sparse(rho, X) for X in ops["sx"]])     # <sx_i>
    sxx_exp = np.array([expect_sparse(rho, X) for X in ops["sx_x"]])  # <sx_i (b + b^dag)>
    nb_exp = float(p_fock @ np.arange(Nb))

    e_mu = mu_vec * sz_exp
    e_J = 0.5 * J * (zz_exp + np.roll(zz_exp, 1))   # roll(zz, 1)[i] = <sz_{i-1} sz_i>
    e_hx = h_x * sx_exp
    e_coup = Gamma * sxx_exp

    E_avg = float(c @ E)                            # <H'>
    sum_rule_err = abs(e_mu.sum() + e_J.sum() + e_hx.sum() + e_coup.sum()
                       + omega * nb_exp - E_avg)

    return {
        "sz": sz_exp, "zz": zz_exp, "sx": sx_exp, "sx_x": sxx_exp,
        "e_mu": e_mu, "e_J": e_J, "e_hx": e_hx, "e_coup": e_coup,
        "nb": nb_exp, "E_avg": E_avg, "sum_rule_err": sum_rule_err,
        "p_top_fock": float(p_fock[-1]),
    }


def run_one(L, Nb, J, mu, Omega_d, omega, kappa, Gamma, seed, compute_gap=True):
    """One (Gamma, realization) point: diagonalize H', find c, return per-site data."""
    mu_vec = sample_disorder(L, mu, seed)
    H, h_x = build_Hprime(L, Nb, J, mu_vec, Gamma, Omega_d, omega, kappa)
    E, U = np.linalg.eigh(H)
    c, diag = steady_state(U, operators(L, Nb)["b"], compute_gap)

    out = {"mu_vec": mu_vec}
    if np.all(np.isfinite(c)):
        out.update(local_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega))
        out["c_min"] = float(c.min())
    else:
        nanL = np.full(L, np.nan)
        out.update({k: nanL for k in ("sz", "zz", "sx", "sx_x", "e_mu", "e_J", "e_hx", "e_coup")})
        out.update({k: np.nan for k in ("nb", "E_avg", "sum_rule_err", "p_top_fock", "c_min")})
    out.update(diag)
    out["min_spacing"] = float(np.min(np.diff(E)))
    return out


# ----------------------------------------------------------------------------
# Sweep and storage
# ----------------------------------------------------------------------------

SITE_KEYS = ("sz", "zz", "sx", "sx_x", "e_mu", "e_J", "e_hx", "e_coup")
SCALAR_KEYS = ("nb", "E_avg", "sum_rule_err", "p_top_fock", "c_min",
               "residual", "lam0", "lam1", "min_spacing")


def run_sweep(L_list, Gamma_grid, Nd, Nb, J, mu, Omega_d, omega, kappa=0.0, power=0.5,
              base_seed=0, out_dir="results", tag="onsite", n_jobs=-1, compute_gap=True):
    """
    For each L, compute every (Gamma, realization) point and save
        <out_dir>/<tag>_L<L>_seed<base_seed>.npz
    containing arrays of shape (nGamma, Nd, L) for per-site quantities and (nGamma, Nd) for
    scalars. The coupling actually used is Gamma = Gamma_grid * L**power (as in the original
    code); both Gamma_grid and Gamma are saved. Returns the list of written paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    Gamma_grid = np.asarray(Gamma_grid, dtype=float)
    seeds = base_seed + np.arange(Nd)
    paths = []

    for L in L_list:
        Gammas = Gamma_grid * L**power
        jobs = [(iG, k) for iG in range(len(Gammas)) for k in range(Nd)]
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(run_one)(L, Nb, J, mu, Omega_d, omega, kappa, Gammas[iG], int(seeds[k]),
                             compute_gap)
            for iG, k in jobs
        )

        nG = len(Gammas)
        data = {key: np.empty((nG, Nd, L)) for key in SITE_KEYS}
        data.update({key: np.empty((nG, Nd)) for key in SCALAR_KEYS})
        for (iG, k), r in zip(jobs, results):
            for key in SITE_KEYS + SCALAR_KEYS:
                data[key][iG, k] = r[key]
        data["mu_vec"] = np.array([sample_disorder(L, mu, int(s)) for s in seeds])  # (Nd, L)

        meta = dict(L=L, Nb=Nb, J=J, mu=mu, Omega_d=Omega_d, omega=omega, kappa=kappa,
                    power=power, base_seed=base_seed, Nd=Nd,
                    h_x_coefficient="-8*Omega_d*omega*Gamma/(kappa**2+4*omega**2)",
                    sz_convention="bit 1 -> +1, bit 0 -> -1 (same as H0)")
        path = os.path.join(out_dir, f"{tag}_L{L}_seed{base_seed}.npz")
        np.savez_compressed(path, Gamma_grid=Gamma_grid, Gamma=Gammas, seeds=seeds,
                            meta=json.dumps(meta), **data)
        paths.append(path)
        print(f"L = {L} done -> {path}")
        print_diagnostics(load_results(path))
    return paths


def load_results(*paths):
    """
    Load one or more .npz files for the same L and parameters. Several files (e.g. runs with
    different base_seed) are concatenated along the realization axis.
    """
    loaded = [dict(np.load(p)) for p in paths]
    metas = [json.loads(str(d["meta"])) for d in loaded]
    ignore = {"base_seed", "Nd"}
    ref = {k: v for k, v in metas[0].items() if k not in ignore}
    for m, d in zip(metas[1:], loaded[1:]):
        if {k: v for k, v in m.items() if k not in ignore} != ref:
            raise ValueError("Files have different parameters; cannot combine.")
        if not np.allclose(d["Gamma"], loaded[0]["Gamma"]):
            raise ValueError("Files have different Gamma grids; cannot combine.")

    out = {"Gamma_grid": loaded[0]["Gamma_grid"], "Gamma": loaded[0]["Gamma"], "meta": ref}
    out["seeds"] = np.concatenate([d["seeds"] for d in loaded])
    out["mu_vec"] = np.concatenate([d["mu_vec"] for d in loaded], axis=0)
    for key in SITE_KEYS + SCALAR_KEYS:
        out[key] = np.concatenate([d[key] for d in loaded], axis=1)
    if len(np.unique(out["seeds"])) != len(out["seeds"]):
        raise ValueError("Duplicate seeds across files; the same realization would be counted twice.")
    return out


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------

ENERGY_TERMS = {"mu": "e_mu", "J": "e_J", "hx": "e_hx", "coup": "e_coup"}


def onsite_energy(data, terms=("mu", "J", "hx", "coup"), include_photon=False):
    """
    e_i built from the chosen terms, shape (nGamma, Nd, L).
    include_photon adds omega <b^dag b> / L to every site (changes the mean, not the variance).
    """
    e = sum(data[ENERGY_TERMS[t]] for t in terms)
    if include_photon:
        L = e.shape[-1]
        e = e + (data["meta"]["omega"] * data["nb"] / L)[..., None]
    return e


def disorder_stats(q):
    """
    Disorder statistics of a per-realization quantity q, shape (nGamma, Nd).
    NaN entries (points without a unique steady state, e.g. Gamma = 0) are ignored.
    Returns dict of (nGamma,) arrays plus the per-realization values themselves.
    """
    n = np.sum(np.isfinite(q), axis=1)
    with warnings.catch_warnings():                     # all-NaN rows -> NaN, silently
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "per_realization": q,                        # (nGamma, Nd)
            "mean": np.nanmean(q, axis=1),
            "median": np.nanmedian(q, axis=1),
            "sem": np.nanstd(q, axis=1) / np.sqrt(np.maximum(n - 1, 1)),
        }


def summarize(x_site):
    """Spatial (population) variance over sites per realization, then disorder statistics.
    x_site: (nGamma, Nd, L)."""
    return disorder_stats(np.var(x_site, axis=-1))


def energy_normalization(data, terms=("mu", "J", "hx", "coup")):
    """
    N = (1/L) sum_i | e_i + omega <b^dag b> / L |,   shape (nGamma, Nd).
    The mean of the ABSOLUTE site energies, with the H'-frame cavity energy omega <b^dag b>
    shared equally among the sites. <b^dag b> counts photons above the coherent background
    alpha (it is not <a^dag a>).
    """
    e_tot = onsite_energy(data, terms, include_photon=True)
    return np.mean(np.abs(e_tot), axis=-1)


def normalized_energy_variance(data, terms=("mu", "J", "hx", "coup")):
    """
    R = Var_i(e_i) / N per realization, shape (nGamma, Nd), with N from energy_normalization.
    The variance is the same with or without the photon term (a uniform shift of all sites);
    the photon term only enters N. Average R over realizations with disorder_stats.
    """
    var = np.var(onsite_energy(data, terms), axis=-1)
    return var / energy_normalization(data, terms)


def print_diagnostics(data, tol_sum_rule=1e-9):
    """Diagnostics over all points that have a unique steady state."""
    m = data["meta"]
    ok = np.isfinite(data["E_avg"])
    data = {k: (np.where(ok, v, np.nan) if k in SCALAR_KEYS else v) for k, v in data.items()}
    print(f"  diagnostics for L = {m['L']} (Nb = {m['Nb']}), {int(ok.sum())}/{ok.size} valid points:")
    print(f"    max |sum rule error|          = {np.nanmax(data['sum_rule_err']):.2e}")
    print(f"    max |A c|                     = {np.nanmax(data['residual']):.2e}")
    print(f"    min c_m                       = {np.nanmin(data['c_min']):.2e}  (should be >= -1e-12)")
    print(f"    max population of top Fock n  = {np.nanmax(data['p_top_fock']):.2e}  (small -> Nb converged)")
    print(f"    min level spacing of H'       = {np.nanmin(data['min_spacing']):.2e}")
    if np.any(np.isfinite(data["lam1"])):
        ratio = data["lam1"] / np.maximum(data["lam0"], 1e-300)
        print(f"    max |lambda_0| of A           = {np.nanmax(data['lam0']):.2e}")
        print(f"    min |lambda_1| of A (gap)     = {np.nanmin(data['lam1']):.2e}")
        print(f"    min gap ratio |l1|/|l0|       = {np.nanmin(ratio):.2e}  (large -> unique steady state)")
    N = energy_normalization(data)
    print(f"    min (1/L) sum_i |e_i + w<b^dag b>/L| = {np.nanmin(N):.2e}  "
          f"(denominator of the normalized plot; must stay well above 0)")
    n_bad = int(np.sum(~ok))
    if n_bad:
        print(f"    WARNING: {n_bad} point(s) had no unique steady state (stored as NaN; "
              f"expected at Gamma = 0)")
    if np.nanmax(data["sum_rule_err"]) > tol_sum_rule:
        print("    WARNING: sum rule violated above tolerance")


def plot_energy_variance(paths_by_L, terms=("mu", "J", "hx", "coup"), stat="mean",
                         error_bars=False, also_spin=False, power_axis=0.5, normalized=False):
    """
    paths_by_L: dict {L: [path, ...]} (several paths per L are concatenated).

    x-axis: Gamma * L**power_axis, where Gamma is the coupling actually used in H'
            (Gamma = Gamma_grid * L**power, with `power` read from the saved run).
            For a run with power = 0 and power_axis = 0.5 this is Gamma_grid * sqrt(L).
    Energy panel:
        normalized=False -> disorder average of Var_i(e_i)
        normalized=True  -> disorder average of Var_i(e_i) / [(1/L) sum_i |e_i + w<b^dag b>/L|]
                            (normalized per realization, then averaged)
    Spin panel (also_spin=True): disorder average of Var_i <sz_i>, never normalized.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2 if also_spin else 1, figsize=(13 if also_spin else 7, 5),
                             squeeze=False)
    for L, paths in sorted(paths_by_L.items()):
        data = load_results(*paths)
        x = data["Gamma"] * L**power_axis
        if normalized:
            q_energy = normalized_energy_variance(data, terms)
        else:
            q_energy = np.var(onsite_energy(data, terms), axis=-1)
        panels = [disorder_stats(q_energy)]
        if also_spin:
            panels.append(summarize(data["sz"]))
        for ax, s in zip(axes[0], panels):
            line, = ax.plot(x, s[stat], marker="o", label=f"L = {L}")
            if error_bars and stat == "mean":
                ax.errorbar(x, s["mean"], yerr=s["sem"], fmt="none",
                            capsize=3, color=line.get_color())

    m = data["meta"]
    if normalized:
        axes[0, 0].set_ylabel(r"$\overline{\mathrm{Var}_i(e_i)\,/\,\frac{1}{L}\sum_i"
                              r"|e_i+\omega\langle b^\dagger b\rangle/L|}$", fontsize=13)
        axes[0, 0].set_title("Normalized on-site energy variance, terms: " + ", ".join(terms))
    else:
        axes[0, 0].set_ylabel(r"$\overline{\mathrm{Var}_i(e_i)}$", fontsize=14)
        axes[0, 0].set_title("On-site energy variance, terms: " + ", ".join(terms))
    if also_spin:
        axes[0, 1].set_ylabel(r"$\overline{\mathrm{Var}_i\langle\sigma^z_i\rangle}$", fontsize=14)
        axes[0, 1].set_title("Spin fluctuations")
    for ax in axes[0]:
        ax.set_xlabel(r"$\Gamma\,L^{%g}$" % power_axis, fontsize=14)
        ax.set_yscale("log")
        ax.legend()
    gamma_in_H = "Gamma_grid" if m["power"] == 0 else f"Gamma_grid * L^{m['power']:g}"
    fig.suptitle(f"J = {m['J']}, mu = {m['mu']}, Omega_d = {m['Omega_d']}, "
                 f"omega = {m['omega']:.3f}, Nb = {m['Nb']}, kappa -> 0, stat = {stat}   |   "
                 f"Gamma in H' = {gamma_in_H}")
    fig.tight_layout()
    plt.show()
