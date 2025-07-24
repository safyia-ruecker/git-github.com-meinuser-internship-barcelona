
import ROOT as R
from ROOT import std
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from apd import AnalysisData

R.ROOT.EnableImplicitMT()

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

parser = argparse.ArgumentParser()
parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL, DDD)")

args = parser.parse_args()

track2 = args.track_type2


# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")

#decay1
root_files_17_d_1 = datasets(name="data_xipikpi_17_magdown_job")
root_files_18_d_1  = datasets(name="data_xipikpi_18_magdown_job")
root_files_16_d_1  = datasets(name="data_xipikpi_16_magdown_job")
root_files_17_u_1  = datasets(name="data_xipikpi_17_magup_job")
root_files_18_u_1 = datasets(name="data_xipikpi_18_magup_job")
root_files_16_u_1 = datasets(name="data_xipikpi_16_magup_job")

root_files_1 = root_files_17_d_1 +root_files_18_d_1 +root_files_16_d_1 +root_files_17_u_1 +root_files_18_u_1 +root_files_16_u_1

tree_name_1 = f'TupleOmegac2XiPiKPi_{track2}/DecayTree'

df = R.ROOT.RDataFrame(tree_name_1, root_files_1)\
    .Filter('Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350')\
    .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9')\
    .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15')\
    .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4')\
    .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

variablen_L0 = ["L0_PX", "L0_PY", "L0_PZ", "pr_PX", "pr_PY", "pr_PZ", "pi_PX", "pi_PY", "pi_PZ"]

pd_data = pd.DataFrame(df.AsNumpy(columns=variablen_L0))
print('Variablen eingelesen')

# alpha, pT bestimmen
def alpha_pT(df, mother, d1, d2):
    # Impulse
    px_m = df[mother+"_PX"].values
    py_m = df[mother+"_PY"].values
    pz_m = df[mother+"_PZ"].values

    px1 = df[d1+"_PX"].values
    py1 = df[d1+"_PY"].values
    pz1 = df[d1+"_PZ"].values

    px2 = df[d2+"_PX"].values
    py2 = df[d2+"_PY"].values
    pz2 = df[d2+"_PZ"].values

    # Einheitsvektor der Flugrichtung
    p_m_b = np.sqrt(px_m**2 + py_m**2 + pz_m**2)
    nx = px_m / p_m_b
    ny = py_m / p_m_b
    nz = pz_m / p_m_b

    # Longitudinalkomponenten
    pL1 = px1*nx + py1*ny + pz1*nz
    pL2 = px2*nx + py2*ny + pz2*nz

    # Nur gültige Events behalten, bei denen pL1 + pL2 ≠ 0
    mask = (pL1 + pL2) != 0
    pL1 = pL1[mask]
    pL2 = pL2[mask]

    tx1 = (px1 - pL1*nx)[mask]
    ty1 = (py1 - pL1*ny)[mask]
    tz1 = (pz1 - pL1*nz)[mask]
    tx2 = (px2 - pL2*nx)[mask]
    ty2 = (py2 - pL2*ny)[mask]
    tz2 = (pz2 - pL2*nz)[mask]

    pt1 = np.sqrt(tx1**2 + ty1**2 + tz1**2)
    pt2 = np.sqrt(tx2**2 + ty2**2 + tz2**2)

    alpha = (pL1 - pL2) / (pL1 + pL2)
    pT = np.minimum(pt1, pt2)
    return alpha, pT




#zerfall 1
alpha2, pT2 = alpha_pT(pd_data, "L0", "pr", "pi")

print('alpha und pT bestimmt')
# Hilfsfunktion für Armenteros-Podolanski-Plot
def plot_armenteros(alpha, pT, m1, m2, M, name, label, tolerance=0.2):
    """
    Zeichnet Armenteros-Podolanski-Plot mit Datenpunkten und analytischer Ellipse inkl. Toleranzbändern.
    """
    # Berechne p*, r_alpha und alpha_0
    p_star = np.sqrt((M**4 - 2*M**2*(m1**2 + m2**2) + (m1**2 - m2**2)**2) / (4*M**2))
    r_alpha = 2 * p_star / M
    alpha_0 = (m1**2 - m2**2) / M**2

    plt.figure(figsize=(8, 6))

    # Datenpunkte plotten
    plt.scatter(alpha, pT, s=3, alpha=0.4, label=label)
    plt.axvline(x=alpha_0, color='black', linestyle='--', label=fr'$\alpha_0 = {alpha_0:.2f}$')

    # Ellipsenformel
    alpha_vals = np.linspace(alpha_0 - 1.5 * r_alpha, alpha_0 + 1.5 * r_alpha, 400)
    def pT_band(a, factor):
        val = factor - ((a - alpha_0)**2) / r_alpha**2
        val = np.clip(val, 0, None)
        return np.sqrt(val * p_star**2)

    # zentrale Ellipse
    pT_vals_ellipse = pT_band(alpha_vals, 1)
    plt.plot(alpha_vals, pT_vals_ellipse, color='blue', linewidth=1.5)

    # Achsen etc.
    plt.xlabel(r'$\alpha = \frac{p_{L1} - p_{L2}}{p_{L1} + p_{L2}}$')
    plt.ylabel(r'$p_T$ [MeV/$c$]')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(name)
    plt.close()

mass_L0 = 1115.68
mass_p  = 938.27
mass_pi = 139.57

plot_armenteros(alpha2, pT2,
                m1=mass_p, m2=mass_pi, M=mass_L0,
                name=f'Plots_Podolanski/decay1_L0_to_ppi_all_data{track2}.pdf',
                label=r'$\Lambda^0 \to p \pi^-$')