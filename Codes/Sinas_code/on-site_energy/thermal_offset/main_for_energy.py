"""
Driver for onsite_energy_steady_state.py.

Run this file (not the module itself):  python main_for_energy.py

    run_simulation = True  -> run the sweep, save one .npz per L, then plot
    run_simulation = False -> skip the computation and plot the files already saved with the
                              same params (reference / normalized / power_axis are plotting
                              choices only and need no new simulation)
"""
import os

import numpy as np

import onsite_energy_steady_state as M

if __name__ == "__main__":   # required: joblib workers re-import this file on Windows
    params = dict(
        L_list=[3, 4, 5, 6],
        Gamma_grid=np.linspace(0.01, 0.3, 30),
        Nd=100,
        Nb=10,
        J=-1.07,
        mu=1.3,
        Omega_d=4.0,
        omega=np.pi / 0.8,
        kappa=0.0,                  # kappa -> 0 limit; only enters h_x
        power=0,                    # Gamma in H' = Gamma_grid * L**power  (0 -> unscaled Gamma)
        base_seed=0,                # run again with base_seed=Nd (etc.) to add realizations
        out_dir="results",
        tag="onsite_bareGamma_th",  # file prefix; keeps these runs apart from earlier ones
        n_jobs=-1,
        compute_gap=True,           # eigenvalues of A for the uniqueness diagnostic (extra D^3 step)
        thermal_reference=True,     # also save the energy-matched Gibbs terms (suffix _th)
    )

    # Plotting choices (post-processing only; changing them needs no new simulation)
    run_simulation = False
    power_axis_value = 0.5          # x-axis = (Gamma in H') * L**power_axis_value
    terms = ("mu", "J", "hx", "coup")
    reference = "thermal"           # None -> Var_i(e_i);  "thermal" -> Var_i(e_i - e_i^th)
    normalized = True              # False -> no normalization
                                    # True  -> / (1/L) sum_i |e_i + w<b^dag b>/L|
                                    # "thermal_var" -> / Var_i(e_i^th)   (dimensionless)

    if run_simulation:
        paths = M.run_sweep(**params)
    else:
        paths = [os.path.join(params["out_dir"],
                              f"{params['tag']}_L{L}_seed{params['base_seed']}.npz")
                 for L in params["L_list"]]

    M.plot_energy_variance({L: [p] for L, p in zip(params["L_list"], paths)},
                           terms=terms, error_bars=True, also_spin=False,
                           power_axis=power_axis_value, normalized=normalized,
                           reference=reference)
