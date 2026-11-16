"""
Half-chain eigenstate entanglement entropy for the spin-boson model (kappa = 0, displaced frame)

  H = H0 + C_H1*H1 + G*H1 (b + b^dag) + omega b^dag b

Same conventions as KL_unperturbed_ham.py / r_statistic_hist.py:
  basis index = n_boson * 2**L + s ; site i = bit i of s ; periodic bonds ;
  mu_j uniform in [-mu, mu], seed = k + base_seed ; G = coupling / L**power_scaling.

Bipartition (pure global state, so S_A is a true entanglement entropy):
  A = spins 0 .. LA-1   (LA = L // 2)
  B = remaining spins  +  the boson mode

For each disorder sample:
  - diagonalise H (eigenvectors needed),
  - keep the central window of levels (by index),
  - optionally keep only states whose <n_boson> lies in nb_range,
  - compute S_A of each kept eigenstate.
Reported per (L, coupling):
  S_A / S_Page       mean over eigenstates, then over disorder (SEM over disorder)
  var(S_A)           variance over eigenstates within a sample, averaged over disorder
"""
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed


# ----------------------------------------------------------------------------
# Hamiltonian (real float64, same conventions as before)
# ----------------------------------------------------------------------------
def spin_diag_H0(J, mu, L, seed):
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
    dim = 2 ** L
    s = np.arange(dim)
    H = np.zeros((dim, dim))
    for i in range(L):
        H[s ^ (1 << i), s] += 1.0
    return H


def build_fixed(L, Nb, omega, Omega_d, coupling, power_scaling, kappa=0.0):
    """Disorder-independent part of H."""
    dim = 2 ** L
    G = coupling / L ** power_scaling
    C_H1 = (-8 * Omega_d * omega * G) / (kappa ** 2 + 4 * omega ** 2)
    b = np.diag(np.sqrt(np.arange(1, Nb)), k=1)
    x = b + b.T
    n_op = np.diag(np.arange(Nb, dtype=float))
    H1s = spin_H1(L)
    return (C_H1 * np.kron(np.eye(Nb), H1s)
            + G * np.kron(x, H1s)
            + omega * np.kron(n_op, np.eye(dim)))


# ----------------------------------------------------------------------------
# Entanglement entropy
# ----------------------------------------------------------------------------
def half_chain_entropies(V, L, Nb, LA):
    """
    V: eigenvectors as COLUMNS, shape (Nb*2**L, m).  Returns S_A for each column.
    A = low LA bits of the spin index (sites 0..LA-1); B = other spins + boson.
    """
    m = V.shape[1]
    dA, dSB = 2 ** LA, 2 ** (L - LA)
    psi = V.T.reshape(m, Nb, dSB, dA)                     # (state, boson, B spins, A spins)
    M = psi.transpose(0, 3, 1, 2).reshape(m, dA, Nb * dSB)  # (state, A, boson x B)
    p = np.linalg.svd(M, compute_uv=False) ** 2           # Schmidt probabilities
    p = np.clip(p, 1e-300, None)
    return -np.sum(p * np.log(p), axis=1)


def page_value(L, Nb, LA):
    dA, dB = 2 ** LA, Nb * 2 ** (L - LA)
    return np.log(dA) - dA / (2.0 * dB)


def one_sample(H_fixed, J, mu, L, Nb, seed, window, nb_range):
    d0 = spin_diag_H0(J, mu, L, seed)
    H = H_fixed + np.diag(np.tile(d0, Nb))
    E, U = np.linalg.eigh(H)
    N = len(E)
    a, c = int(window[0] * N), int(window[1] * N)
    V = U[:, a:c]
    if nb_range is not None:                              # optional photon-number filter
        n_of_basis = np.repeat(np.arange(Nb), 2 ** L)
        nb = n_of_basis @ (V ** 2)                        # <n_boson> of each eigenstate
        V = V[:, (nb >= nb_range[0]) & (nb <= nb_range[1])]
    if V.shape[1] == 0:
        return np.nan, np.nan, 0
    S = half_chain_entropies(V, L, Nb, L // 2)
    return S.mean(), S.var(), V.shape[1]


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def main():
    # ---- parameters (edit these) ------------------------------------------
    J, mu = -1.07, 1.3
    Omega_d, omega = 4.0, np.pi / 0.8
    Nb, Nd, base_seed = 10, 100, 0
    L_list = [4, 5, 6, 7]
    couplings = np.linspace(0.02, 0.5, 13)   # value of Gamma * L**power_scaling
    power_scaling = 0.0
    window = (0.2, 0.8)                      # central fraction of levels (by index)
    nb_range = None                          # e.g. (2.0, 4.0) to restrict to a photon-number window
    # -----------------------------------------------------------------------

    res = {}
    for L in L_list:
        LA = L // 2
        page = page_value(L, Nb, LA)
        for c in couplings:
            Hf = build_fixed(L, Nb, omega, Omega_d, c, power_scaling)
            out = Parallel(n_jobs=-1)(
                delayed(one_sample)(Hf, J, mu, L, Nb, k + base_seed, window, nb_range)
                for k in range(Nd))
            Sm = np.array([o[0] for o in out])
            Sv = np.array([o[1] for o in out])
            ok = ~np.isnan(Sm)
            n = ok.sum()
            res[(L, c)] = dict(
                ratio=Sm[ok].mean() / page,
                ratio_err=Sm[ok].std(ddof=1) / np.sqrt(n) / page if n > 1 else np.nan,
                S=Sm[ok].mean(), var=Sv[ok].mean(),
                var_err=Sv[ok].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan)
            print(f"L={L} c={c:.3f}: S_A={res[(L, c)]['S']:.3f}  S_A/Page={res[(L, c)]['ratio']:.3f}"
                  f"±{res[(L, c)]['ratio_err']:.3f}  var={res[(L, c)]['var']:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for L in L_list:
        ax[0].errorbar(couplings, [res[(L, c)]['ratio'] for c in couplings],
                       yerr=[res[(L, c)]['ratio_err'] for c in couplings], marker="o", ms=3, label=f"L={L}")
        ax[1].errorbar(couplings, [res[(L, c)]['var'] for c in couplings],
                       yerr=[res[(L, c)]['var_err'] for c in couplings], marker="o", ms=3, label=f"L={L}")
    ax[0].axhline(1.0, color="g", ls="--", lw=1)
    ax[0].set_ylabel(r"$\langle S_A\rangle / S_{\rm Page}$")
    ax[1].set_ylabel(r"var$(S_A)$ over eigenstates")
    for a_ in ax:
        a_.set_xlabel(f"Γ L^{power_scaling:.2g}")
        a_.legend()
    fig.suptitle(f"Half-chain entropy (B includes boson), Nd={Nd}, Nb={Nb}, window={window}, nb_range={nb_range}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("half_chain_entropy.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
