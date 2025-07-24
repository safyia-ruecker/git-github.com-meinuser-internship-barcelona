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

parser = argparse.ArgumentParser(description="Plot Omegac_M")
parser.add_argument("-tt", "--track_type1", help="Specify the track type1 (LL, DD)")
parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL, DDD)")
parser.add_argument("-d", "--decay_type", help="Specify the decay type (1, 2, 3)")
args = parser.parse_args()

track1 = args.track_type1
track2 = args.track_type2
decay = args.decay_type

# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")


#data_omegapipipi_17_magdown_job_pfns = datasets(polarity="magdown", eventtype="94000000", datatype="2017")
#print(data_omegapipipi_17_magdown_job_pfns)

if decay == '1':
    root_files_17_d = datasets(name="data_xipikpi_17_magdown_job")
    root_files_18_d = datasets(name="data_xipikpi_18_magdown_job")
    root_files_16_d = datasets(name="data_xipikpi_16_magdown_job")
    root_files_17_u = datasets(name="data_xipikpi_17_magup_job")
    root_files_18_u = datasets(name="data_xipikpi_18_magup_job")
    root_files_16_u = datasets(name="data_xipikpi_16_magup_job")
    root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

    print('len_files (gesamt):', len(root_files))
    tree_name = f'TupleOmegac2XiPiKPi_{track2}/DecayTree'
    name = f'{track2}_161718ud'

    # f vor Filterung
    rdf_raw = R.ROOT.RDataFrame(tree_name, root_files)

    # daten vor filter zählen
    #n_before = rdf_raw.Count().GetValue()
    #print(f"Anzahl Kandidaten vor Filter (Zerfall 1): {n_before}")

    df = rdf_raw\
    .Filter('Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350')\
    .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9')\
    .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15')\
    .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4')\
    .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

    #elementar
    # df = df.Define("E_pi_L0", "sqrt(pi_PX*pi_PX + pi_PY*pi_PY + pi_PZ*pi_PZ + pi_M*pi_M)") \
    # .Define("E_pr", "sqrt(pr_PX*pr_PX + pr_PY*pr_PY + pr_PZ*pr_PZ + pr_M*pr_M)") \
    # .Define("PX_tot1", "pi_PX + pr_PX") \
    # .Define("PY_tot1", "pi_PY + pr_PY") \
    # .Define("PZ_tot1", "pi_PZ + pr_PZ") \
    # .Define("E_tot1",  "E_pi_L0 + E_pr") \
    # .Define("L0_M_inv", "sqrt(pow(E_tot1,2) - pow(PX_tot1,2) - pow(PY_tot1,2) - pow(PZ_tot1,2))") \
    # .Define("E_L0", "sqrt(L0_PX*L0_PX + L0_PY*L0_PY + L0_PZ*L0_PZ + L0_M_inv*L0_M_inv)") \
    # .Define("E_pi_Xi", "sqrt(pi_Xi_PX*pi_Xi_PX + pi_Xi_PY*pi_Xi_PY + pi_Xi_PZ*pi_Xi_PZ + pi_Xi_M*pi_Xi_M)") \
    # .Define("PX_tot2", "pi_Xi_PX + L0_PX") \
    # .Define("PY_tot2", "pi_Xi_PY + L0_PY") \
    # .Define("PZ_tot2", "pi_Xi_PZ + L0_PZ") \
    # .Define("E_tot2",  "E_pi_Xi + E_L0") \
    # .Define("Xi_M_inv", "sqrt(pow(E_tot2,2) - pow(PX_tot2,2) - pow(PY_tot2,2) - pow(PZ_tot2,2))") \
    # .Define("E_Xi", "sqrt(Xi_PX*Xi_PX + Xi_PY*Xi_PY + Xi_PZ*Xi_PZ + Xi_M_inv*Xi_M_inv)") \
    # .Define("E_K",     "sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + K_M*K_M)") \
    # .Define("E_pi1",   "sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + pi_Omegac_1_M*pi_Omegac_1_M)") \
    # .Define("E_pi2",   "sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + pi_Omegac_2_M*pi_Omegac_2_M)") \
    # .Define("PX_tot", "Xi_PX + K_PX + pi_Omegac_1_PX + pi_Omegac_2_PX") \
    # .Define("PY_tot", "Xi_PY + K_PY + pi_Omegac_1_PY + pi_Omegac_2_PY") \
    # .Define("PZ_tot", "Xi_PZ + K_PZ + pi_Omegac_1_PZ + pi_Omegac_2_PZ") \
    # .Define("E_tot",  "E_Xi + E_K + E_pi1 + E_pi2") \
    # .Define("Omegac_M_inv", "sqrt(pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2))") \

    #Xi und L0 direkt
    df = df.Define("E_L0", "sqrt(L0_PX*L0_PX + L0_PY*L0_PY + L0_PZ*L0_PZ + L0_M*L0_M)") \
    .Define("E_Xi", "sqrt(Xi_PX*Xi_PX + Xi_PY*Xi_PY + Xi_PZ*Xi_PZ + Xi_M*Xi_M)") \
    .Define("E_K",     "sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + K_M*K_M)") \
    .Define("E_pi1",   "sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + pi_Omegac_1_M*pi_Omegac_1_M)") \
    .Define("E_pi2",   "sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + pi_Omegac_2_M*pi_Omegac_2_M)") \
    .Define("PX_tot", "Xi_PX + K_PX + pi_Omegac_1_PX + pi_Omegac_2_PX") \
    .Define("PY_tot", "Xi_PY + K_PY + pi_Omegac_1_PY + pi_Omegac_2_PY") \
    .Define("PZ_tot", "Xi_PZ + K_PZ + pi_Omegac_1_PZ + pi_Omegac_2_PZ") \
    .Define("E_tot",  "E_Xi + E_K + E_pi1 + E_pi2") \
    .Define("Omegac_M_inv", "sqrt(pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2))") \



    print('Filter abgeschlossen')



# elif decay == '2':
#     root_files_17_d = datasets(name="data_omegapipipi_17_magdown_job")
#     root_files_18_d = datasets(name="data_omegapipipi_18_magdown_job")
#     root_files_16_d = datasets(name="data_omegapipipi_16_magdown_job")
#     root_files_17_u = datasets(name="data_omegapipipi_17_magup_job")
#     root_files_18_u = datasets(name="data_omegapipipi_18_magup_job")
#     root_files_16_u = datasets(name="data_omegapipipi_16_magup_job")
#     root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

#     print('len_files (gesamt):', len(root_files))
#     tree_name = f'TupleOmegac2OmegaPiPiPi_{track2}/DecayTree'
#     name = f'{track2}_161718ud'

#     # Dateien ohne DDD tree weg (2016)
#     if track2 == "DDD":
#         root_files = root_files_17_d+root_files_18_d+root_files_17_u+root_files_18_u


#     df = R.ROOT.RDataFrame(tree_name, root_files)\
#     .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
#     .Filter('pi_Omegac_1_PT > 350 && pi_Omegac_2_PT > 350 && pi_mi_Omegac_PT > 350') \
#     .Filter('abs(Omega_M - 1672) < 15 && abs(L0_M - 1115) < 10 && Omegac_ENDVERTEX_CHI2 < 9') \
#     .Filter('pi_Omegac_1_IPCHI2_OWNPV > 1.9 && pi_Omegac_2_IPCHI2_OWNPV > 1.9 && pi_mi_Omegac_IPCHI2_OWNPV > 1.9') \
#     .Filter('Omegac_FDCHI2_OWNPV > 15 && Omega_FDCHI2_OWNPV > 30') \
#     .Filter('pi_Omegac_1_ProbNNpi*(1 - pi_Omegac_1_ProbNNk) > 0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk) > 0.4') \
#     .Filter('pi_mi_Omegac_ProbNNpi*(1 - pi_mi_Omegac_ProbNNk) > 0.4 && Omegac_DIRA_OWNPV > 0.9999') 

#     #podolanski cuts Omega
#     alpha0     = 0.358
#     r_alpha    = 0.25
#     p_star     = 200
#     tolerance  = 0.2

#     # if track2 == "DDD":
#     #     df = df.Define("PX_m", "Omega_PX").Define("PY_m", "Omega_PY").Define("PZ_m", "Omega_PZ") \
#     #         .Define("PX1", "L0_PX").Define("PY1", "L0_PY").Define("PZ1", "L0_PZ") \
#     #         .Define("PX2", "K_PX").Define("PY2", "K_PY").Define("PZ2", "K_PZ") \
#     #         .Define("P_m_b", "sqrt(PX_m*PX_m + PY_m*PY_m + PZ_m*PZ_m)") \
#     #         .Define("nx", "PX_m / P_m_b").Define("ny", "PY_m / P_m_b").Define("nz", "PZ_m / P_m_b") \
#     #         .Define("pL1", "PX1*nx + PY1*ny + PZ1*nz").Define("pL2", "PX2*nx + PY2*ny + PZ2*nz") \
#     #         .Define("denom", "pL1 + pL2").Filter("denom != 0") \
#     #         .Define("alpha", "(pL1 - pL2) / denom") \
#     #         .Define("tx1", "PX1 - pL1*nx").Define("ty1", "PY1 - pL1*ny").Define("tz1", "PZ1 - pL1*nz") \
#     #         .Define("tx2", "PX2 - pL2*nx").Define("ty2", "PY2 - pL2*ny").Define("tz2", "PZ2 - pL2*nz") \
#     #         .Define("pt1", "sqrt(tx1*tx1 + ty1*ty1 + tz1*tz1)").Define("pt2", "sqrt(tx2*tx2 + ty2*ty2 + tz2*tz2)") \
#     #         .Define("pT", "pt1 < pt2 ? pt1 : pt2") \
#     #         .Define("ellipse_val", f"pow(alpha - {alpha0}, 2) / pow({r_alpha}, 2) + pow(pT, 2) / pow({p_star}, 2)") \
#     #         .Filter(f"ellipse_val >= {1 - tolerance} && ellipse_val <= {1 + tolerance}") \


#     print('Filter abgeschlossen')




# elif decay == '3':
#     root_files_17_d = datasets(name="data_xikspi_17_magdown_job")
#     root_files_18_d = datasets(name="data_xikspi_18_magdown_job")
#     root_files_16_d = datasets(name="data_xikspi_16_magdown_job")
#     root_files_17_u = datasets(name="data_xikspi_17_magup_job")
#     root_files_18_u = datasets(name="data_xikspi_18_magup_job")
#     root_files_16_u = datasets(name="data_xikspi_16_magup_job")
#     root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u
#     print('len_files (gesamt):', len(root_files))
#     tree_name = f'TupleOmegac2XiKs0Pi_{track2}_{track1}/DecayTree'
#     name = f'{track2}_{track1}_161718ud'


#     df = R.ROOT.RDataFrame(tree_name, root_files) \
#     .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
#     .Filter('pi_Omegac_PT > 350 && pi_Omegac_IPCHI2_OWNPV > 1') \
#     .Filter('KS0_PT > 400 && KS0_IPCHI2_OWNPV > 1.4 ') \
#     .Filter('abs(KS0_M - 497.6) < 25 && KS0_ENDVERTEX_CHI2<9') \
#     .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10 && Xi_FDCHI2_OWNPV > 25') \
#     .Filter('pi_Omegac_ProbNNpi * (1 - pi_Omegac_ProbNNk) > 0.4') \
#     .Filter('Omegac_ENDVERTEX_CHI2 < 9 && Omegac_FDCHI2_OWNPV > 15 && Omegac_DIRA_OWNPV > 0.9999')
#     print('Filter abgeschlossen')



# 95% interval
def interval(data, percent):
    n = len(data)
    sorted_data = np.sort(data)
    k = int(percent * n)
    min_breite = np.inf
    min_interval = (None, None)
    for i in range(n - k + 1):
        l = sorted_data[i]
        r = sorted_data[i + k - 1]
        breite = r - l
        if breite < min_breite:
            min_breite = breite
            min_interval = (l, r)
    return min_breite, min_interval

# plots
def hists(particle, unit):
    data = pd_data[particle]
    _, (l, r) = interval(data, 0.95)
    bins = np.linspace(l, r, 50)

    plt.figure()
    plt.hist(data, bins=bins, label=f'M_inv aus Xi pi K pi', color='blue', histtype='step')
    plt.xlabel(f'{particle} {unit}')
    plt.ylabel('Häufigkeit')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f'Plots_zerfall{decay}/{particle}_DDL_halbroh.png')
    plt.close()


#damit pd shcneller lädt 
if decay == '1':
    mass_data = df.Take[R.Double_t]("Omegac_M_inv")
    pd_data = pd.DataFrame({'Omegac_M_inv': mass_data})
    hists('Omegac_M_inv', '[MeV/$c^2$]')
elif decay in ['2', '3']:
    mass_data = df.Take[R.Double_t]("Omegac_M")
    pd_data = pd.DataFrame({'Omegac_M': mass_data})
    hists('Omegac_M', '[MeV/$c^2$]')

print('pd ausgeführt')