"""
Half-chain eigenstate entanglement entropy vs energy density (all eigenstates).

Needs half_chain_entropy.py in the same folder (reuses its Hamiltonian and entropy code).

Each dot is one eigenstate from one disorder sample:
    x = energy density  eps = (E - E_min) / (E_max - E_min)   (per sample)
    y = S_A / S_Page    (A = left L//2 spins; B = other spins + boson)
    color = <n_boson> of the eigenstate
Red line = disorder-pooled mean in energy-density bins, shaded = std over eigenstates in the bin.
The top of the spectrum is distorted by the boson cutoff Nb (states piled up near n = Nb-1).
"""
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import half_chain_entropy_claude as h


def one_sample_full(H_fixed, J, mu, L, Nb, seed):
    d0 = h.spin_diag_H0(J, mu, L, seed)
    E, U = np.linalg.eigh(H_fixed + np.diag(np.tile(d0, Nb)))
    eps = (E - E[0]) / (E[-1] - E[0])
    n_of_basis = np.repeat(np.arange(Nb), 2 ** L)
    nb = n_of_basis @ (U ** 2)                      # <n_boson> per eigenstate
    S = h.half_chain_entropies(U, L, Nb, L // 2)
    return eps, S, nb


def main():
    # ---- parameters (edit these) ------------------------------------------
    J, mu = -1.07, 1.3
    Omega_d, omega = 4.0, np.pi / 0.8
    Nb, Nd, base_seed = 10, 50, 0
    L_list = [4, 5, 6]
    couplings = [0.05, 0.1, 0.3]       # value of Gamma * L**power_scaling
    power_scaling = 0.0
    n_bins = 30
    # -----------------------------------------------------------------------

    fig, axes = plt.subplots(len(couplings), len(L_list),
                             figsize=(3.8 * len(L_list), 3.0 * len(couplings)),
                             sharex=True, sharey=True, squeeze=False)
    edges = np.linspace(0, 1, n_bins + 1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    sc = None
    for a, c in enumerate(couplings):
        for b, L in enumerate(L_list):
            Hf = h.build_fixed(L, Nb, omega, Omega_d, c, power_scaling)
            out = Parallel(n_jobs=-1)(
                delayed(one_sample_full)(Hf, J, mu, L, Nb, k + base_seed) for k in range(Nd))
            eps = np.concatenate([o[0] for o in out])
            S = np.concatenate([o[1] for o in out]) / h.page_value(L, Nb, L // 2)
            nb = np.concatenate([o[2] for o in out])

            ax = axes[a, b]
            sc = ax.scatter(eps, S, c=nb, s=1, alpha=0.35, cmap="viridis", vmin=0, vmax=Nb - 1,
                            rasterized=True)
            idx = np.digitize(eps, edges) - 1
            m = np.array([S[idx == i].mean() if (idx == i).any() else np.nan for i in range(n_bins)])
            sd = np.array([S[idx == i].std() if (idx == i).any() else np.nan for i in range(n_bins)])
            ax.plot(cen, m, "r-", lw=1.6)
            ax.fill_between(cen, m - sd, m + sd, color="r", alpha=0.15)
            ax.axhline(1.0, color="g", ls="--", lw=0.8)
            ax.set_title(f"L={L}, ΓL^{power_scaling:.2g}={c}", fontsize=9)
            if a == len(couplings) - 1:
                ax.set_xlabel("energy density ε")
            if b == 0:
                ax.set_ylabel(r"$S_A / S_{\rm Page}$")
            print(f"L={L} c={c}: mean S_A/Page over all states = {S.mean():.3f}")

    fig.colorbar(sc, ax=axes, label=r"$\langle n_{\rm boson}\rangle$", shrink=0.8)
    fig.suptitle(f"Half-chain entropy vs energy density (Nd={Nd}, Nb={Nb})", fontsize=10)
    fig.savefig("entropy_vs_energy.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
