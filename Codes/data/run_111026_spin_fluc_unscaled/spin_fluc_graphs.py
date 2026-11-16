import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import eigvals
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pandas as pd
from scipy.optimize import brentq
import sys
import os
from joblib import Parallel, delayed


l_array = [6, 7, 8]
Nb = 10
Nd = 1000
J = -1.07
mu = 1.3
Omd = 4
omeg = 3.927


gamma_array = np.load(f"./b0/unscaled_gamma.npy")



plt.figure()

power = 1/2

power_y = 0

for l in l_array:
    spatial_var_array = []
    var_over_mean = []
    gamma_root_l = []
    seom_ratio = []

    for gamma in gamma_array:
        spatial_var_disorder = []
        var_over_mean_disorder = []
        
        file_name_spin = f"./b0/Spin_j_unscaled_gam_{np.round(gamma,3)}_L{l}_J_{J}_mu_{mu}_Omd_{Omd}_omeg_{omeg}_Nb_{Nb}_Nd_{Nd}.npy"
        if os.path.exists(file_name_spin):
            spin_data = np.load(file_name_spin)
            gamma_root_l.append(gamma)
            for j in range(Nd):
                var_spin = np.var(spin_data[j])
                spatial_var_disorder.append(var_spin)
                ratio = var_spin / np.mean(np.abs(spin_data[j]))
                var_over_mean_disorder.append(ratio)
            spatial_var_array.append(np.mean(spatial_var_disorder))
            var_over_mean.append(np.mean(var_over_mean_disorder))
            seom_ratio.append(np.std(var_over_mean_disorder) / np.sqrt(Nd-1))
            

    gamma_root_l = np.array(gamma_root_l) * np.power(l, power)
    #plt.plot(gamma_root_l * extra_scaling, spatial_var_array, label=f"L = {l}", marker='o')
    line, = plt.plot(gamma_root_l, np.array(var_over_mean)*np.power(l, power_y), label=f"L = {l}", marker='o')
    plt.errorbar(gamma_root_l, var_over_mean, yerr=seom_ratio, fmt='o', capsize=5, color=line.get_color())

plt.xlabel(f"Γ*L^{np.round(power, 3)}")
#plt.ylabel("Spatial Variance of Spin <δS(Γ*√L)>")
plt.ylabel(f"Variance / Mean of Spin: <δS/S(Γ)>*L^{np.round(power_y, 3)}")
#plt.ylim(0, .3)
#plt.xscale("log")
#plt.xlim(0, 1.5)
#plt.xscale("log")
plt.yscale("log")
plt.title(f"Variance / Mean of Spin <δS/S> vs ΓL^{np.round(power, 3)} for (J, μ, Ω_d, ω, N_b, N_d) = ({J}, {mu}, {Omd}, {omeg}, {Nb}, {Nd})")
plt.legend()

plt.show()
