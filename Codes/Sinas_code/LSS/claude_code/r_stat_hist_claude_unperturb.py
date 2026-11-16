"""
Disorder-pooled r-statistic histograms for the spin-boson model

  H = H0 + C_H1*H1 + G*H1 (b + b^dag) + omega b^dag b       (kappa = 0, displaced frame)

Conventions are identical to KL_unperturbed_ham.py:
  - sigma_z: bit 0 -> -1 in the field term, bit 1 -> +1 (J term uses equal/unequal bits)
  - periodic bonds, mu_j uniform in [-mu, mu], seed = k + base_seed (MT19937)
  - G = coupling / L**power_scaling, C_H1 = -8*Omega_d*omega*G / (kappa^2 + 4 omega^2)

How the disorder average is done (important):
  * r = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) is computed INSIDE each realization,
    using only the central window of the spectrum (by level index).
  * The r values from all realizations are POOLED into one histogram.
  * Energies are never averaged across realizations.
"""

'''
SOMETHING TO NOTE: THIS WAS CLAUDE'S CODE, I CROSSED REFERENCED IT WITH MINE AND MADE SURE IT WORKED

'''

import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

_trapz = getattr(np, 'trapezoid', None) or np.trapz   # NumPy 2 renamed trapz

R_POISSON = 0.3863
R_GOE = 0.5307          # large-N GOE value (Wigner-like surmise gives 0.5359)


# ----------------------------------------------------------------------------
# Hamiltonian (same conventions as your code, vectorised, real float64)
# ----------------------------------------------------------------------------
def spin_diag_H0(J, mu, L, seed):
    """Diagonal of the spin Hamiltonian H0 for one disorder realization."""
    rng = np.random.Generator(np.random.MT19937(seed))
    h = 2 * mu * rng.random(L) - mu
    s = np.arange(2 ** L)
    bits = [(s >> i) & 1 for i in range(L)]
    d = np.zeros(2 ** L)
    for i in range(L):
        j = (i + 1) % L
        d += J * np.where(bits[i] == bits[j], 1.0, -1.0)
        d += h[i] * np.where(bits[i] == 0, -1.0, 1.0)
    return d


def spin_H1(L):
    """sum_i sigma^x_i in the computational basis."""
    dim = 2 ** L
    s = np.arange(dim)
    H = np.zeros((dim, dim))
    for i in range(L):
        H[s ^ (1 << i), s] += 1.0
    return H


class Model:
    """Everything that does not depend on the disorder realization (built once per L, coupling)."""

    def __init__(self, L, Nb, omega, Omega_d, coupling, power_scaling, kappa=0.0):
        self.L, self.Nb = L, Nb
        dim = 2 ** L
        G = coupling / L ** power_scaling
        C_H1 = (-8 * Omega_d * omega * G) / (kappa ** 2 + 4 * omega ** 2)
        b = np.diag(np.sqrt(np.arange(1, Nb)), k=1)
        x = b + b.T
        n_op = np.diag(np.arange(Nb, dtype=float))
        H1s = spin_H1(L)
        # Disorder-independent part: boson ladder + both H1 couplings
        self.H_fixed = (C_H1 * np.kron(np.eye(Nb), H1s)
                        + G * np.kron(x, H1s)
                        + omega * np.kron(n_op, np.eye(dim)))
        self.G, self.C_H1 = G, C_H1


def r_values_one_sample(model, J, mu, seed, window, tol=1e-10):
    """r-statistic values from the central window of one disorder realization."""
    d0 = spin_diag_H0(J, mu, model.L, seed)
    H = model.H_fixed + np.diag(np.tile(d0, model.Nb))   # kron(eye(Nb), diag(d0))
    E = np.linalg.eigvalsh(H)
    N = len(E)
    E = E[int(window[0] * N): int(window[1] * N)]
    s = np.diff(E)
    s1, s2 = s[:-1], s[1:]
    ok = (s1 > tol) & (s2 > tol)                          # drop exact/near degeneracies
    r = np.minimum(s1[ok], s2[ok]) / np.maximum(s1[ok], s2[ok])
    return r, int((~ok).sum())


# ----------------------------------------------------------------------------
# Reference distributions and bin-integrated KL
# ----------------------------------------------------------------------------
def p_poisson(r):
    return 2.0 / (1.0 + r) ** 2


def p_goe(r):
    return (27.0 / 4.0) * (r + r ** 2) / (1.0 + r + r ** 2) ** 2.5


def bin_probs(pdf, edges, n_sub=400):
    """Probability of each bin = integral of pdf over the bin (not value at bin center)."""
    P = np.empty(len(edges) - 1)
    for i in range(len(P)):
        r = np.linspace(edges[i], edges[i + 1], n_sub + 1)
        P[i] = _trapz(pdf(r), r)
    return P / P.sum()


def kl_hist_vs_ref(r_all, ref_P, edges, eps=1e-12):
    counts, _ = np.histogram(r_all, bins=edges)
    P = counts / counts.sum()
    P = np.clip(P, eps, None)
    Q = np.clip(ref_P, eps, None)
    return float(np.sum(P * np.log(P / Q)))


# ----------------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------------
def collect(L, coupling, J, mu, Omega_d, omega, Nb, Nd, base_seed, power_scaling, window):
    model = Model(L, Nb, omega, Omega_d, coupling, power_scaling)
    out = Parallel(n_jobs=-1)(
        delayed(r_values_one_sample)(model, J, mu, k + base_seed, window) for k in range(Nd))
    r_list = [o[0] for o in out]
    n_dropped = sum(o[1] for o in out)
    return r_list, n_dropped


def summarize(r_list, edges, P_goe, P_poi, n_boot=200, seed=0):
    r_all = np.concatenate(r_list)
    r_means = np.array([r.mean() for r in r_list])
    sem = r_means.std(ddof=1) / np.sqrt(len(r_means)) if len(r_means) > 1 else np.nan
    # bootstrap over disorder realizations (resample whole samples, then pool)
    rng = np.random.default_rng(seed)
    kg, kp = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(r_list), len(r_list))
        rb = np.concatenate([r_list[i] for i in idx])
        kg.append(kl_hist_vs_ref(rb, P_goe, edges))
        kp.append(kl_hist_vs_ref(rb, P_poi, edges))
    return dict(r_all=r_all, r_mean=r_means.mean(), r_sem=sem,
                KL_goe=np.mean(kg), KL_goe_err=np.std(kg),
                KL_poi=np.mean(kp), KL_poi_err=np.std(kp))


def main():
    # ---- parameters (edit these) ------------------------------------------
    J, mu = -1.07, 1.3
    Omega_d, omega = 4.0, np.pi / 0.8
    Nb, Nd, base_seed = 10, 200, 0
    L_list = [4, 5, 6, 7]
    couplings = [0.2, 0.4, 1]         # value of Gamma * L**power_scaling
    power_scaling = 1/2                  # 0, 1/6, 1/2, ... (Gamma = coupling / L**power)
    window = (0.2, 0.8)                  # central fraction of the spectrum (by level index)
    n_bins = 40
    # -----------------------------------------------------------------------

    edges = np.linspace(0, 1, n_bins + 1)
    P_goe, P_poi = bin_probs(p_goe, edges), bin_probs(p_poisson, edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rr = np.linspace(0, 1, 400)

    fig, axes = plt.subplots(len(couplings), len(L_list),
                             figsize=(3.6 * len(L_list), 3.0 * len(couplings)),
                             sharex=True, squeeze=False)
    summary = {}
    for a, c in enumerate(couplings):
        for b, L in enumerate(L_list):
            r_list, n_drop = collect(L, c, J, mu, Omega_d, omega, Nb, Nd,
                                     base_seed, power_scaling, window)
            S = summarize(r_list, edges, P_goe, P_poi)
            summary[(c, L)] = S
            ax = axes[a, b]
            ax.hist(S["r_all"], bins=edges, density=True, alpha=0.7, color="steelblue")
            ax.plot(rr, p_poisson(rr), "r--", lw=1.3, label="Poisson")
            ax.plot(rr, p_goe(rr), "g--", lw=1.3, label="GOE")
            ax.axvline(S["r_mean"], color="k", ls=":", lw=1)
            ax.set_title(f"L={L}, ΓL^{power_scaling:.2g}={c}\n"
                         f"<r>={S['r_mean']:.3f}±{S['r_sem']:.3f}", fontsize=9)
            if a == len(couplings) - 1:
                ax.set_xlabel("r")
            if b == 0:
                ax.set_ylabel("P(r)")
            if a == 0 and b == 0:
                ax.legend(fontsize=8)
            print(f"L={L} c={c}: <r>={S['r_mean']:.4f}±{S['r_sem']:.4f} | "
                  f"KL(data||GOE)={S['KL_goe']:.4f}±{S['KL_goe_err']:.4f} | "
                  f"KL(data||Poisson)={S['KL_poi']:.4f}±{S['KL_poi_err']:.4f} | "
                  f"pooled r={len(S['r_all'])}, dropped(deg)={n_drop}")
    fig.suptitle(f"r-statistic (pooled over Nd={Nd} samples, window={window}, Nb={Nb}), "
                 f"(J, μ, Ωd, ω)=({J}, {mu}, {Omega_d}, {omega:.4f})", fontsize=10)
    fig.tight_layout()
    fig.savefig("r_statistic_hist.png", dpi=150)

    # ---- bonus: <r> vs coupling, one curve per L (same data, cheap) -------
    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    for L in L_list:
        m = [summary[(c, L)]["r_mean"] for c in couplings]
        e = [summary[(c, L)]["r_sem"] for c in couplings]
        ax2.errorbar(couplings, m, yerr=e, marker="o", label=f"L={L}")
    ax2.axhline(R_POISSON, color="r", ls="--", lw=1)
    ax2.axhline(R_GOE, color="g", ls="--", lw=1)
    ax2.set_xlabel(f"Γ L^{power_scaling:.2g}")
    ax2.set_ylabel("<r>")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig("r_mean_vs_coupling.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
