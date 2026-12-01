"""
Validation for onsite_energy_steady_state.py. Run from a folder that also contains
infinitesmal_SPIN_fluc_dense.py (the original code; its final main_parallelize() call is skipped).

Part 1: H', the steady state c, and <sz_i> agree with the original code; every term agrees with a
        brute-force sum_m c_m (U^T O U)_mm; the energy sum rule holds.
Part 2: the exact Lindblad steady state at small kappa converges to the kappa -> 0 result.
"""
print("=== Part 1: comparison with the original code and brute force ===")
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
src = open("infinitesmal_SPIN_fluc_dense.py").read().replace("\nmain_parallelize()", "\n")
orig = {}
exec(src, orig)
import onsite_energy_steady_state as M

J, mu, Od, om, kap = -1.07, 1.3, 4.0, np.pi/0.8, 0.0
for L, Nb in [(3, 8), (4, 10)]:
    for Gg in [0.05, 0.3]:
        G = Gg*np.sqrt(L)
        for seed in [0, 3, 7]:
            # --- original construction ---
            H1 = orig["H_1"](L, Nb); b = orig["create_b"](Nb, 1, L); bd = b.conj().T
            Hn = orig["b_dagger_b"](om, b, bd, L); H2 = H1 @ (b + bd)
            C = (-8*Od*om*G)/(kap**2 + 4*om**2)
            H_o = orig["H_0"](J, mu, L, Nb, seed) + H1*C + H2*G + Hn
            # --- new construction ---
            muv = M.sample_disorder(L, mu, seed)
            H_n, hx = M.build_Hprime(L, Nb, J, muv, G, Od, om, kap)
            assert np.allclose(H_o.real, H_n, atol=1e-13) and np.abs(H_o.imag).max() == 0
            E, U = np.linalg.eigh(H_n)
            # original steady state (eig + argmin) vs new (solve)
            c_o = orig["rho_ss"](U.astype(complex), b, Hn/om, kap, om, L, Nb)
            c_n, d = M.steady_state(U, M.operators(L, Nb)["b"])
            # original spin observable (opposite sz sign) vs new
            s_o = np.array([orig["cal_local_spin"](j, c_n, U, Nb, L).real for j in range(L)])
            r = M.local_terms(U, c_n, E, L, Nb, J, muv, G, hx, om)
            # brute force: <O> = sum_m c_m (U^T O U)_mm for every term, user's style
            ops = M.operators(L, Nb)
            bf = lambda O: float(np.sum(c_n * np.diag(U.T @ O @ U)))
            sx_bf = np.array([bf(X.toarray()) for X in ops["sx"]])
            sxx_bf = np.array([bf(X.toarray()) for X in ops["sx_x"]])
            print(f"L={L} G={G:.3f} seed={seed}: |c_o-c_n|={np.abs(c_o-c_n).max():.1e} "
                  f"|sz+orig|={np.abs(r['sz']+s_o).max():.1e} "
                  f"var match={abs(np.var(r['sz'])-np.var(s_o)):.1e} "
                  f"|sx-bf|={np.abs(r['sx']-sx_bf).max():.1e} |sxx-bf|={np.abs(r['sx_x']-sxx_bf).max():.1e} "
                  f"sumrule={r['sum_rule_err']:.1e} gap={d['lam1']:.1e} lam0={d['lam0']:.1e}")
print("\n=== Part 2: comparison with the full Lindblad steady state at small kappa ===")

def lindblad_ss(H, b, kappa):
    D = H.shape[0]; I = sp.identity(D, format="csr")
    Hs, bs = sp.csr_matrix(H), sp.csr_matrix(b); n = (bs.T @ bs).tocsr()
    # row-major vec: vec(A rho B) = (A kron B^T) vec(rho)
    Lv = -1j*(sp.kron(Hs, I) - sp.kron(I, Hs.T)) + kappa*(sp.kron(bs, bs) - 0.5*sp.kron(n, I) - 0.5*sp.kron(I, n.T))
    Lv = Lv.tolil(); Lv[0, :] = sp.identity(D).reshape(1, D*D)   # replace a row with Tr(rho) = 1
    rhs = np.zeros(D*D, complex); rhs[0] = 1
    rho = spla.spsolve(Lv.tocsc(), rhs).reshape(D, D)
    return 0.5*(rho + rho.conj().T)

J, mu, Od, om = -1.07, 1.3, 4.0, np.pi/0.8
L, Nb, seed = 3, 6, 1
ops = M.operators(L, Nb)
for G in [0.15, 0.6]:
    muv = M.sample_disorder(L, mu, seed)
    H0, hx0 = M.build_Hprime(L, Nb, J, muv, G, Od, om, 0.0)
    E, U = np.linalg.eigh(H0)
    c, d = M.steady_state(U, ops["b"])
    ref = M.local_terms(U, c, E, L, Nb, J, muv, G, hx0, om)
    e_ref = ref["e_mu"] + ref["e_J"] + ref["e_hx"] + ref["e_coup"]
    print(f"Gamma = {G}: min spacing of H' = {np.min(np.diff(E)):.1e}, e_i (kappa->0) = {np.round(e_ref, 5)}")
    for kap in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        H, hx = M.build_Hprime(L, Nb, J, muv, G, Od, om, kap)
        rho = lindblad_ss(H, ops["b"].toarray(), kap)
        p = np.real(np.diag(rho)).reshape(Nb, 2**L).sum(0)
        sz, zz = M.spin_tables(L)
        tr = lambda O: np.real(np.sum(O.toarray() * rho.T))
        e = (muv*(sz@p) + 0.5*J*((zz@p) + np.roll(zz@p, 1))
             + hx*np.array([tr(X) for X in ops["sx"]]) + G*np.array([tr(X) for X in ops["sx_x"]]))
        print(f"   kappa = {kap:.0e}: max|e_i - e_i(kappa->0)| = {np.abs(e - e_ref).max():.2e}, "
              f"|Var diff| = {abs(np.var(e) - np.var(e_ref)):.2e}")
