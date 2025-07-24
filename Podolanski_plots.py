
import ROOT as R
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from apd import AnalysisData

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

# Argumente für Track- und Zerfalltypen
parser = argparse.ArgumentParser()
parser.add_argument("-tt", "--track_type1", help="help=Specify the track type1 (LL, DD)", default="DD")
parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL, DDD)", default="DDD")
args = parser.parse_args()

track1 = args.track_type1
track2 = args.track_type2

#daten direkt einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")

# zerfall 1: Omegac → Xi pi K pi
files1 = datasets(name="data_xipikpi_17_magdown_job")
tree1 = f"TupleOmegac2XiPiKPi_{track2}/DecayTree"
df1 = R.ROOT.RDataFrame(tree1, files1) \
    .Filter('abs(Omegac_M-2695)<50 && Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350') \
    .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9') \
    .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15') \
    .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4') \
    .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

# zerfall 2: Omegac → Omega pi pi pi
files2 = datasets(name="data_omegapipipi_17_magdown_job")[:35]
tree2 = f"TupleOmegac2OmegaPiPiPi_{track2}/DecayTree"
df2 = R.ROOT.RDataFrame(tree2, files2) \
    .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
    .Filter('pi_Omegac_1_PT > 350 && pi_Omegac_2_PT > 350 && pi_mi_Omegac_PT > 350') \
    .Filter('abs(Omega_M - 1672) < 15 && abs(L0_M - 1115) < 10 && Omegac_ENDVERTEX_CHI2 < 9') \
    .Filter('pi_Omegac_1_IPCHI2_OWNPV > 1.9 && pi_Omegac_2_IPCHI2_OWNPV > 1.9 && pi_mi_Omegac_IPCHI2_OWNPV > 1.9') \
    .Filter('Omegac_FDCHI2_OWNPV > 15 && Omega_FDCHI2_OWNPV > 30') \
    .Filter('pi_Omegac_1_ProbNNpi*(1 - pi_Omegac_1_ProbNNk) > 0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk) > 0.4') \
    .Filter('pi_mi_Omegac_ProbNNpi*(1 - pi_mi_Omegac_ProbNNk) > 0.4 && Omegac_DIRA_OWNPV > 0.9999')

# zerfall 3: Omegac → Xi KS0 pi
files3 = datasets(name="data_xikspi_17_magdown_job")[:35]
tree3 = f"TupleOmegac2XiKs0Pi_{track2}_{track1}/DecayTree"
df3 = R.ROOT.RDataFrame(tree3, files3) \
    .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
    .Filter('pi_Omegac_PT > 350 && pi_Omegac_IPCHI2_OWNPV > 1.9') \
    .Filter('KS0_PT > 400 && KS0_IPCHI2_OWNPV > 2.4') \
    .Filter('abs(KS0_M - 497.6) < 15') \
    .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10 && Xi_FDCHI2_OWNPV > 25') \
    .Filter('pi_Omegac_ProbNNpi * (1 - pi_Omegac_ProbNNk) > 0.4') \
    .Filter('Omegac_ENDVERTEX_CHI2 < 9 && Omegac_FDCHI2_OWNPV > 15 && Omegac_DIRA_OWNPV > 0.9999')

print('Filter abgeschlossen')
# variablen bei jedem der zweikörperzerfälle
#Xi
variablen_Xi = ["Xi_PX", "Xi_PY", "Xi_PZ","L0_PX", "L0_PY", "L0_PZ", "pi_Xi_PX", "pi_Xi_PY", "pi_Xi_PZ"]

#Omega
variablen_Omega = ["Omega_PX", "Omega_PY", "Omega_PZ","L0_PX", "L0_PY", "L0_PZ","K_PX", "K_PY", "K_PZ"]

#L0
variablen_L0 = ["L0_PX", "L0_PY", "L0_PZ", "pr_PX", "pr_PY", "pr_PZ", "pi_PX", "pi_PY", "pi_PZ"]

#Ks
variablen_Ks = ["KS0_PX","KS0_PY","KS0_PZ","pi_KS0_1_PX","pi_KS0_1_PY","pi_KS0_1_PZ","pi_KS0_2_PX","pi_KS0_2_PY","pi_KS0_2_PZ"]


pdf1 = pd.DataFrame(df1.AsNumpy(columns=variablen_Xi+variablen_L0))
pdf2 = pd.DataFrame(df2.AsNumpy(columns=variablen_Omega+variablen_L0))
pdf3 = pd.DataFrame(df3.AsNumpy(columns=variablen_Xi+variablen_L0+variablen_Ks))
print('Variablen eingelesen')


def alpha_pT(df, mother, d1, d2):
    # momenta
    px_m = df[mother+"_PX"].values
    py_m = df[mother+"_PY"].values
    pz_m = df[mother+"_PZ"].values

    px1 = df[d1+"_PX"].values
    py1 = df[d1+"_PY"].values
    pz1 = df[d1+"_PZ"].values

    px2 = df[d2+"_PX"].values
    py2 = df[d2+"_PY"].values
    pz2 = df[d2+"_PZ"].values

    # n vektor flight direction
    p_m_b = np.sqrt(px_m**2 + py_m**2 + pz_m**2)
    nx = px_m / p_m_b
    ny = py_m / p_m_b
    nz = pz_m / p_m_b

    #longitudinal components
    pL1 = px1*nx + py1*ny + pz1*nz
    pL2 = px2*nx + py2*ny + pz2*nz

    # just valid events where pL1 + pL2 not 0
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




#decay 1
alpha1, pT1 = alpha_pT(pdf1, "Xi", "L0", "pi_Xi")
alpha2, pT2 = alpha_pT(pdf1, "L0", "pr", "pi")

#decay 2
alpha3, pT3 = alpha_pT(pdf2, "Omega", "L0", "K")
alpha4, pT4 = alpha_pT(pdf2, "L0", "pr", "pi")

#decay 3
alpha5, pT5 = alpha_pT(pdf3, "Xi", "L0", "pi_Xi")
alpha6, pT6 = alpha_pT(pdf3, "L0", "pr", "pi")
alpha7, pT7 = alpha_pT(pdf3, "KS0", "pi_KS0_1", "pi_KS0_2")
print('alpha und pT bestimmt')

def plot_alpha_pt(alpha, pT, name, label, m1, m2, M, tolerance):

    #parameter
    p_star = np.sqrt((M**4 - 2*M**2*(m1**2+m2**2) + (m1**2-m2**2)**2)/(4*M**2))
    r_alpha = 2*p_star/M
    alpha_0 = (m1**2-m2**2)/M**2

    plt.figure(figsize=(8, 6))
    plt.scatter(alpha, pT, s=3, alpha=0.4, label=label)
    plt.axvline(x=alpha_0, color='black', linestyle='--', label=fr'$\alpha_0 = {alpha_0:.2f}$')

    alpha_vals = np.linspace(alpha_0 - 1.5*r_alpha, alpha_0 + 1.5*r_alpha, 400)

    # funktion für bänder ellpise
    def pT_band(a, factor):
        val = factor - ((a - alpha_0)**2) / r_alpha**2
        val = np.clip(val, 0, None)  # negatives ausschließen
        return np.sqrt(val * p_star**2)

    # ellipsenränder zeichnen
    for t, ls, lab in [((1 + tolerance), '-', '+20% Grenze'),
                       ((1 - tolerance), '--', '−20% Grenze')]:
        pT_vals = pT_band(alpha_vals, t)
        plt.plot(alpha_vals, pT_vals, color='red', linestyle=ls, linewidth=1, label=lab)
    pT_vals_ellipse = pT_band(alpha_vals, 1) #ursprungsellipse
    plt.plot(alpha_vals,  pT_vals_ellipse,  color='blue', linewidth=1.5)

    plt.xlabel(r'$\alpha = \frac{p_{L1} - p_{L2}}{p_{L1} + p_{L2}}$')
    plt.ylabel(r'$p_T$ [MeV/$c$]')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(name)
    plt.close()


mass_L0= 1115.68
mass_Xi= 1321.71
mass_Omega= 1672.45
mass_K= 493.68
mass_p= 938.27
mass_pi= 139.57
mass_KS0= 497.61


# decay 1
plot_alpha_pt(alpha1, pT1,
              f'Plots_Podolanski/decay1_Xi_to_L0pi_{track2}.pdf',
              r'$\Xi^- \to \Lambda^0 \pi^-$',
              mass_L0, mass_pi, mass_Xi, 0.2)

plot_alpha_pt(alpha2, pT2,
              f'Plots_Podolanski/decay1_L0_to_ppi_{track2}.pdf',
              r'$\Lambda^0 \to p \pi^-$',
              mass_p, mass_pi, mass_L0, 0.1)

#decay 2
plot_alpha_pt(alpha3, pT3,
              f'Plots_Podolanski/decay2_Omega_to_L0K_{track2}.pdf',
              r'$\Omega^- \to \Lambda^0 K^-$',
              mass_L0, mass_K, mass_Omega, 0.2)

# plot_alpha_pt(alpha4, pT4,
#               f'Plots_Podolanski/decay2_L0_to_ppi_{track2}.pdf',
#               r'$\Lambda^0 \to p \pi^-$',
#               mass_p, mass_pi, mass_L0, 0.1)

#decay 3
plot_alpha_pt(alpha5, pT5,
              f'Plots_Podolanski/decay3_Xi_to_L0pi_{track2}.pdf',
              r'$\Xi^- \to \Lambda^0 \pi^-$',
              mass_L0, mass_pi, mass_Xi, 0.2)

# plot_alpha_pt(alpha6, pT6,
#               f'Plots_Podolanski/decay3_L0_to_ppi_{track2}.pdf',
#               r'$\Lambda^0 \to p \pi^-$',
#               mass_p, mass_pi, mass_L0, 0.1)


# plot_alpha_pt(alpha7, pT7,
#               f'Plots_Podolanski/decay3_KS_to_pipi_{track2}.pdf',
#               r'$K_S^0 \to \pi^+ \pi^-$',
#               mass_pi, mass_pi, mass_KS0,  0.1)



