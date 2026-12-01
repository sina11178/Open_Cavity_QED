import numpy as np
import onsite_energy_steady_state as M

if __name__ == "__main__":
    params = dict(
        L_list=[3, 4, 5, 6],
        Gamma_grid=np.linspace(0.01, 0.5, 50),
        Nd=100,
        Nb=10,
        J=-1.07,
        mu=1.3,
        Omega_d=4.0,
        omega=np.pi / 0.8,
        kappa=0.0,          # kappa -> 0 limit; only enters h_x
        power=0,          # Gamma = Gamma_grid * L**power --> Plugs the scaled gamma into Hamiltonian
        base_seed=0,        # run again with base_seed=Nd (etc.) to add realizations
        out_dir="results",
        n_jobs=-1,
        compute_gap=True,   # eigenvalues of A for the uniqueness diagnostic (extra D^3 step)
    )
    paths = M.run_sweep(**params)
    power_axis_value=0.5  # Scales x-axis by L^power_axis_value

    M.plot_energy_variance({L: [p] for L, p in zip(params["L_list"], paths)},
                         error_bars=True, also_spin=True, power_axis=power_axis_value)
