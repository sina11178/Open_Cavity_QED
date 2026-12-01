"""
On-site energy of the kappa -> 0 steady state of the driven, leaky spin-cavity model,
with an energy-matched Gibbs (thermal) reference for every disorder realization.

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

Thermal reference (one beta per realization, per Gamma and L):
    rho_th = exp(-beta* H') / Z = sum_m w_m |m><m|,   w_m = exp(-beta* E_m) / Z
    beta* is fixed by energy matching:   sum_m w_m E_m = sum_m c_m E_m  (= <H'>_ss).
    It is unique because d<E>_beta / d beta = -Var_beta(E) < 0. It is negative when <H'>_ss lies
    above the beta = 0 average of the truncated spectrum; such points are flagged (beta_negative),
    because that average depends on the photon cutoff Nb.
    rho_th is diagonal in the same eigenbasis as rho_ss, so the thermal terms e_i^th are computed
    by the same code as e_i with c replaced by w. The deviation from equilibrium is
        delta e_i = e_i - e_i^th.

Conventions (identical to infinitesmal_SPIN_fluc_dense.py):
    * Tensor ordering (boson) (x) (spin); full basis index k = n * 2^L + s.
    * Spin i is bit i of s. sigma_z: bit 0 -> -1, bit 1 -> +1 (the H0 / "Koki" convention).
      This one convention is used for H0 AND for every measured observable.
    * Realization k uses MT19937(seed = base_seed + k), so realizations match the earlier runs.

Workflow (this file is a library; run it from main_for_energy.py):
    The sweep must be started from a separate script that imports this module, because the
    joblib worker processes need to import it by name (running this file directly as
    __main__ breaks the pickling of the cached operator functions).
    1. run_sweep(...)    -> expensive part; saves per-site expectation values term by term,
                            for rho_ss and (if thermal_reference=True) for rho_th, plus
                            diagnostics, to one .npz file per L.
    2. load_results(...) -> loads (and optionally concatenates extra realizations).
    3. onsite_energy(...), energy_variance(...), plot_energy_variance(...)
                         -> cheap post-processing; no recomputation needed.
"""

import json
import os
import warnings
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.optimize import brentq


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
# Gibbs reference with energy matching
# ----------------------------------------------------------------------------

def gibbs_weights(E, beta):
    """w_m = exp(-beta E_m) / Z, computed with the exponent shifted to avoid overflow."""
    x = -beta * np.asarray(E, dtype=float)
    x = x - x.max()
    w = np.exp(x)
    return w / w.sum()


def match_beta(E, E_target, max_abs_beta=1e12):
    """
    The unique beta with sum_m w_m(beta) E_m = E_target.

    <E>_beta decreases monotonically from max(E) (beta -> -inf) through mean(E) (beta = 0)
    to min(E) (beta -> +inf), so the root is bracketed by expanding from beta = 0 in the
    direction set by the sign of mean(E) - E_target, found with brentq and polished with
    Newton steps (d<E>/dbeta = -Var_beta(E)). Returns NaN if E_target is not strictly inside
    (min(E), max(E)) or no bracket is found below max_abs_beta.
    """
    E = np.asarray(E, dtype=float)
    E_min, E_max, E_inf = E.min(), E.max(), E.mean()
    if not (E_min < E_target < E_max):
        return np.nan

    def g(beta):
        return gibbs_weights(E, beta) @ E - E_target

    if g(0.0) == 0.0:
        return 0.0
    sign = 1.0 if E_target < E_inf else -1.0        # +1 -> beta > 0, -1 -> beta < 0
    b = sign / (E_max - E_min)
    while sign * g(b) > 0:                          # energy not yet past the target
        b *= 2.0
        if abs(b) > max_abs_beta:
            return np.nan
    lo, hi = (0.0, b) if sign > 0 else (b, 0.0)
    beta = brentq(g, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=500)

    for _ in range(3):                              # Newton polish
        w = gibbs_weights(E, beta)
        mean = w @ E
        var = w @ (E - mean) ** 2
        if var <= 0:
            break
        step = (mean - E_target) / var              # beta_new = beta + g / Var
        if not np.isfinite(step):
            break
        beta_new = beta + step
        if abs(gibbs_weights(E, beta_new) @ E - E_target) < abs(mean - E_target):
            beta = beta_new
        else:
            break
    return float(beta)


# ----------------------------------------------------------------------------
# Expectation values and on-site energy terms
# ----------------------------------------------------------------------------

def expect_sparse(rho, O):
    """Tr(rho O) for sparse O, without forming rho @ O."""
    O = O.tocoo()
    return float(np.sum(O.data * rho[O.col, O.row]))


def local_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega):
    """
    Per-site expectation values in rho = U diag(c) U^T, and the four on-site energy terms.
    Used for both rho_ss (c = steady-state populations) and rho_th (c = Gibbs weights).
    Diagonal operators (sz, sz sz, b^dag b) only need the populations p_k = rho_kk;
    sx_i and sx_i (b + b^dag) need the full rho.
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


SITE_KEYS = ("sz", "zz", "sx", "sx_x", "e_mu", "e_J", "e_hx", "e_coup")
SCALAR_KEYS = ("nb", "E_avg", "sum_rule_err", "p_top_fock", "c_min",
               "residual", "lam0", "lam1", "min_spacing")
THERMAL_SITE_KEYS = tuple(k + "_th" for k in SITE_KEYS)
THERMAL_SCALAR_KEYS = ("beta_th", "energy_match_err", "nb_th", "p_top_fock_th",
                       "sum_rule_err_th", "beta_negative", "tv_distance", "width_ratio")


def site_keys(thermal):
    return SITE_KEYS + (THERMAL_SITE_KEYS if thermal else ())


def scalar_keys(thermal):
    return SCALAR_KEYS + (THERMAL_SCALAR_KEYS if thermal else ())


def thermal_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega):
    """
    Energy-matched Gibbs reference for one realization: beta*, the same per-site terms in
    rho_th (keys with suffix _th), and diagnostics comparing c with the Gibbs weights w:
        tv_distance = (1/2) sum_m |c_m - w_m|          (0 -> rho_ss is exactly Gibbs)
        width_ratio = std_c(E) / std_w(E)             (1 -> same energy spread as Gibbs)
    """
    E_ss = float(c @ E)
    beta = match_beta(E, E_ss)
    if not np.isfinite(beta):
        out = {k: np.full(L, np.nan) for k in THERMAL_SITE_KEYS}
        out.update({k: np.nan for k in THERMAL_SCALAR_KEYS})
        return out

    w = gibbs_weights(E, beta)
    th = local_terms(U, w, E, L, Nb, J, mu_vec, Gamma, h_x, omega)
    out = {k + "_th": th[k] for k in SITE_KEYS}
    var_c = float(c @ (E - E_ss) ** 2)
    var_w = float(w @ (E - E_ss) ** 2)              # same mean, by construction
    out.update({
        "beta_th": beta,
        "energy_match_err": abs(float(w @ E) - E_ss),
        "nb_th": th["nb"],
        "p_top_fock_th": th["p_top_fock"],
        "sum_rule_err_th": th["sum_rule_err"],
        "beta_negative": float(beta < 0),
        "tv_distance": 0.5 * float(np.sum(np.abs(c - w))),
        "width_ratio": np.sqrt(var_c / var_w) if var_w > 0 else np.nan,
    })
    return out


def run_one(L, Nb, J, mu, Omega_d, omega, kappa, Gamma, seed, compute_gap=True,
            thermal_reference=True):
    """One (Gamma, realization) point: diagonalize H', find c, return per-site data."""
    mu_vec = sample_disorder(L, mu, seed)
    H, h_x = build_Hprime(L, Nb, J, mu_vec, Gamma, Omega_d, omega, kappa)
    E, U = np.linalg.eigh(H)
    c, diag = steady_state(U, operators(L, Nb)["b"], compute_gap)

    out = {"mu_vec": mu_vec}
    valid = bool(np.all(np.isfinite(c)))
    if valid:
        out.update(local_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega))
        out["c_min"] = float(c.min())
    else:
        out.update({k: np.full(L, np.nan) for k in SITE_KEYS})
        out.update({k: np.nan for k in ("nb", "E_avg", "sum_rule_err", "p_top_fock", "c_min")})
    out.update(diag)
    out["min_spacing"] = float(np.min(np.diff(E)))

    if thermal_reference:
        if valid:
            out.update(thermal_terms(U, c, E, L, Nb, J, mu_vec, Gamma, h_x, omega))
        else:
            out.update({k: np.full(L, np.nan) for k in THERMAL_SITE_KEYS})
            out.update({k: np.nan for k in THERMAL_SCALAR_KEYS})
    return out


# ----------------------------------------------------------------------------
# Sweep and storage
# ----------------------------------------------------------------------------

def run_sweep(L_list, Gamma_grid, Nd, Nb, J, mu, Omega_d, omega, kappa=0.0, power=0.5,
              base_seed=0, out_dir="results", tag="onsite", n_jobs=-1, compute_gap=True,
              thermal_reference=True):
    """
    For each L, compute every (Gamma, realization) point and save
        <out_dir>/<tag>_L<L>_seed<base_seed>.npz
    containing arrays of shape (nGamma, Nd, L) for per-site quantities and (nGamma, Nd) for
    scalars. The coupling actually used is Gamma = Gamma_grid * L**power; both Gamma_grid and
    Gamma are saved. With thermal_reference=True the energy-matched Gibbs terms (suffix _th)
    and the reference diagnostics are saved as well. Returns the list of written paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    Gamma_grid = np.asarray(Gamma_grid, dtype=float)
    seeds = base_seed + np.arange(Nd)
    skeys, ckeys = site_keys(thermal_reference), scalar_keys(thermal_reference)
    paths = []

    for L in L_list:
        Gammas = Gamma_grid * L**power
        jobs = [(iG, k) for iG in range(len(Gammas)) for k in range(Nd)]
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(run_one)(L, Nb, J, mu, Omega_d, omega, kappa, Gammas[iG], int(seeds[k]),
                             compute_gap, thermal_reference)
            for iG, k in jobs
        )

        nG = len(Gammas)
        data = {key: np.empty((nG, Nd, L)) for key in skeys}
        data.update({key: np.empty((nG, Nd)) for key in ckeys})
        for (iG, k), r in zip(jobs, results):
            for key in skeys + ckeys:
                data[key][iG, k] = r[key]
        data["mu_vec"] = np.array([sample_disorder(L, mu, int(s)) for s in seeds])  # (Nd, L)

        meta = dict(L=L, Nb=Nb, J=J, mu=mu, Omega_d=Omega_d, omega=omega, kappa=kappa,
                    power=power, base_seed=base_seed, Nd=Nd,
                    h_x_coefficient="-8*Omega_d*omega*Gamma/(kappa**2+4*omega**2)",
                    sz_convention="bit 1 -> +1, bit 0 -> -1 (same as H0)",
                    thermal_reference=bool(thermal_reference))
        if thermal_reference:
            meta["beta_definition"] = "energy matching: sum_m w_m(beta) E_m = sum_m c_m E_m"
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
    different base_seed) are concatenated along the realization axis. Files written before the
    thermal reference existed load as thermal_reference = False; files with and without the
    thermal reference cannot be combined.
    """
    loaded = [dict(np.load(p)) for p in paths]
    metas = [json.loads(str(d["meta"])) for d in loaded]
    for m in metas:
        m.setdefault("thermal_reference", False)
    ignore = {"base_seed", "Nd"}
    ref = {k: v for k, v in metas[0].items() if k not in ignore}
    for m, d in zip(metas[1:], loaded[1:]):
        if {k: v for k, v in m.items() if k not in ignore} != ref:
            raise ValueError("Files have different parameters (or only some have the thermal "
                             "reference); cannot combine.")
        if not np.allclose(d["Gamma"], loaded[0]["Gamma"]):
            raise ValueError("Files have different Gamma grids; cannot combine.")

    thermal = ref["thermal_reference"]
    out = {"Gamma_grid": loaded[0]["Gamma_grid"], "Gamma": loaded[0]["Gamma"], "meta": ref}
    out["seeds"] = np.concatenate([d["seeds"] for d in loaded])
    out["mu_vec"] = np.concatenate([d["mu_vec"] for d in loaded], axis=0)
    for key in site_keys(thermal) + scalar_keys(thermal):
        out[key] = np.concatenate([d[key] for d in loaded], axis=1)
    if len(np.unique(out["seeds"])) != len(out["seeds"]):
        raise ValueError("Duplicate seeds across files; the same realization would be counted twice.")
    return out


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------

ENERGY_TERMS = {"mu": "e_mu", "J": "e_J", "hx": "e_hx", "coup": "e_coup"}


def _require_thermal(data):
    if not data["meta"].get("thermal_reference", False):
        raise ValueError("These files have no thermal reference; rerun with thermal_reference=True.")


def thermal_onsite_energy(data, terms=("mu", "J", "hx", "coup"), include_photon=False):
    """e_i^th in the energy-matched Gibbs state, shape (nGamma, Nd, L)."""
    _require_thermal(data)
    e = sum(data[ENERGY_TERMS[t] + "_th"] for t in terms)
    if include_photon:
        L = e.shape[-1]
        e = e + (data["meta"]["omega"] * data["nb_th"] / L)[..., None]
    return e


def onsite_energy(data, terms=("mu", "J", "hx", "coup"), include_photon=False, reference=None):
    """
    e_i built from the chosen terms, shape (nGamma, Nd, L).
    include_photon adds omega <b^dag b> / L to every site (changes the mean, not the variance).
    reference="thermal" returns delta e_i = e_i - e_i^th (same terms; photon term included in
    both or neither, so it only contributes the uniform shift omega(<n> - <n>_th)/L).
    """
    if reference not in (None, "thermal"):
        raise ValueError("reference must be None or 'thermal'")
    e = sum(data[ENERGY_TERMS[t]] for t in terms)
    if include_photon:
        L = e.shape[-1]
        e = e + (data["meta"]["omega"] * data["nb"] / L)[..., None]
    if reference == "thermal":
        e = e - thermal_onsite_energy(data, terms, include_photon)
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
    The mean of the ABSOLUTE steady-state site energies, with the H'-frame cavity energy
    omega <b^dag b> shared equally among the sites. <b^dag b> counts photons above the coherent
    background alpha (it is not <a^dag a>).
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


NORMALIZATIONS = {False: "none", None: "none", "none": "none",
                  True: "mean_abs", "mean_abs": "mean_abs", "thermal_var": "thermal_var"}


def energy_variance(data, terms=("mu", "J", "hx", "coup"), reference=None, normalized=False):
    """
    Per-realization spatial variance of the on-site energy, shape (nGamma, Nd).
        reference = None       -> Var_i(e_i)
        reference = "thermal"  -> Var_i(e_i - e_i^th)
        normalized = False / "none"       -> as above
        normalized = True / "mean_abs"    -> divided by (1/L) sum_i |e_i + w<b^dag b>/L|
        normalized = "thermal_var"        -> divided by Var_i(e_i^th)  (dimensionless)
    Each realization is normalized first; average over realizations with disorder_stats.
    """
    norm = NORMALIZATIONS.get(normalized)
    if norm is None:
        raise ValueError(f"normalized must be one of {sorted(map(str, NORMALIZATIONS))}")
    var = np.var(onsite_energy(data, terms, reference=reference), axis=-1)
    if norm == "mean_abs":
        return var / energy_normalization(data, terms)
    if norm == "thermal_var":
        return var / np.var(thermal_onsite_energy(data, terms), axis=-1)
    return var


def print_diagnostics(data, tol_sum_rule=1e-9):
    """Diagnostics over all points that have a unique steady state."""
    m = data["meta"]
    thermal = m.get("thermal_reference", False)
    ok = np.isfinite(data["E_avg"])
    data = {k: (np.where(ok, v, np.nan) if k in scalar_keys(thermal) else v)
            for k, v in data.items()}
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
          f"(denominator of the mean_abs normalization; must stay well above 0)")

    if thermal:
        beta = data["beta_th"]
        n_fail = int(np.sum(ok & ~np.isfinite(beta)))
        var_th = np.var(thermal_onsite_energy(data), axis=-1)
        print("    thermal reference (beta* from energy matching):")
        print(f"      beta* range                 = [{np.nanmin(beta):.3e}, {np.nanmax(beta):.3e}]")
        print(f"      fraction with beta* < 0     = {np.nanmean(data['beta_negative']):.3f}")
        print(f"      max energy-match error      = {np.nanmax(data['energy_match_err']):.2e}")
        print(f"      max |thermal sum rule err|  = {np.nanmax(data['sum_rule_err_th']):.2e}")
        print(f"      max top-Fock pop. in rho_th = {np.nanmax(data['p_top_fock_th']):.2e}  (small -> Nb ok for rho_th)")
        print(f"      TV distance c vs w (median, max) = {np.nanmedian(data['tv_distance']):.3f}, "
              f"{np.nanmax(data['tv_distance']):.3f}")
        print(f"      energy width ratio std_c/std_w (median, min, max) = "
              f"{np.nanmedian(data['width_ratio']):.3f}, {np.nanmin(data['width_ratio']):.3f}, "
              f"{np.nanmax(data['width_ratio']):.3f}")
        print(f"      min Var_i(e_i^th)           = {np.nanmin(var_th):.2e}  "
              f"(denominator of the thermal_var normalization)")
        if n_fail:
            print(f"      WARNING: beta* could not be found for {n_fail} valid point(s) (stored as NaN)")
        if np.nanmax(data["beta_negative"]) > 0:
            print("      NOTE: some points need beta* < 0 (<H'>_ss above the beta = 0 average of the "
                  "truncated spectrum); this depends on Nb.")

    n_bad = int(np.sum(~ok))
    if n_bad:
        print(f"    WARNING: {n_bad} point(s) had no unique steady state (stored as NaN; "
              f"expected at Gamma = 0)")
    if np.nanmax(data["sum_rule_err"]) > tol_sum_rule:
        print("    WARNING: sum rule violated above tolerance")


def _energy_ylabel(reference, norm):
    num = r"\mathrm{Var}_i(e_i - e_i^{\rm th})" if reference == "thermal" else r"\mathrm{Var}_i(e_i)"
    if norm == "mean_abs":
        return (r"$\overline{" + num + r"\,/\,\frac{1}{L}\sum_i"
                r"|e_i+\omega\langle b^\dagger b\rangle/L|}$")
    if norm == "thermal_var":
        return r"$\overline{" + num + r"\,/\,\mathrm{Var}_i(e_i^{\rm th})}$"
    return r"$\overline{" + num + r"}$"


def plot_energy_variance(paths_by_L, terms=("mu", "J", "hx", "coup"), stat="mean",
                         error_bars=False, also_spin=False, power_axis=0.5, normalized=False,
                         reference=None):
    """
    paths_by_L: dict {L: [path, ...]} (several paths per L are concatenated).

    x-axis: Gamma * L**power_axis, where Gamma is the coupling actually used in H'
            (Gamma = Gamma_grid * L**power, with `power` read from the saved run).
            For a run with power = 0 and power_axis = 0.5 this is Gamma_grid * sqrt(L).
    Energy panel: disorder average of energy_variance(data, terms, reference, normalized):
        reference  = None or "thermal" (subtract the energy-matched Gibbs value site by site)
        normalized = False/"none", True/"mean_abs", or "thermal_var"
    Spin panel (also_spin=True): disorder average of Var_i <sz_i>, never normalized.
    """
    import matplotlib.pyplot as plt

    norm = NORMALIZATIONS.get(normalized)
    if norm is None:
        raise ValueError(f"normalized must be one of {sorted(map(str, NORMALIZATIONS))}")

    fig, axes = plt.subplots(1, 2 if also_spin else 1, figsize=(13 if also_spin else 7, 5),
                             squeeze=False)
    for L, paths in sorted(paths_by_L.items()):
        data = load_results(*paths)
        x = data["Gamma"] * L**power_axis
        panels = [disorder_stats(energy_variance(data, terms, reference, norm))]
        if also_spin:
            panels.append(summarize(data["sz"]))
        for ax, s in zip(axes[0], panels):
            line, = ax.plot(x, s[stat], marker="o", label=f"L = {L}")
            if error_bars and stat == "mean":
                ax.errorbar(x, s["mean"], yerr=s["sem"], fmt="none",
                            capsize=3, color=line.get_color())

    m = data["meta"]
    axes[0, 0].set_ylabel(_energy_ylabel(reference, norm), fontsize=13)
    what = "Deviation from Gibbs" if reference == "thermal" else "On-site energy variance"
    axes[0, 0].set_title(f"{what}, terms: " + ", ".join(terms)
                         + ("" if norm == "none" else f", normalized: {norm}"))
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
