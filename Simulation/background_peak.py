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

parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL, DDD)")
args = parser.parse_args()

track2 = args.track_type2


# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")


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


# df = rdf_raw\
# .Filter('Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350')\
# .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9')\
# .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15')\
# .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4')\
# .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

#lockerere filter
df = rdf_raw\
.Filter('Omegac_PT>500 && K_PT>200 && pi_Omegac_1_PT>150 && pi_Omegac_2_PT>150')\
.Filter('abs(Xi_M-1321)<35 && abs(L0_M-1115)<30 && Omegac_ENDVERTEX_CHI2 < 13')\
.Filter('K_IPCHI2_OWNPV>2.2 && pi_Omegac_1_IPCHI2_OWNPV>1.0 && pi_Omegac_2_IPCHI2_OWNPV>1.0 && Omegac_FDCHI2_OWNPV>8')\
.Filter('Xi_FDCHI2_OWNPV>15 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.2 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.2')\
.Filter('K_ProbNNk*(1-K_ProbNNpi)>0.15 && Omegac_DIRA_OWNPV > 0.9999')


df = (df
    .Define("E_Lambda", "sqrt(L0_PX*L0_PX + L0_PY*L0_PY + L0_PZ*L0_PZ + 1116*1116)")
    .Define("E_pi_Xi_but_K", "sqrt(pi_Xi_PX*pi_Xi_PX + pi_Xi_PY*pi_Xi_PY + pi_Xi_PZ*pi_Xi_PZ + 494*494)")
    .Define("E_K_but_pi", "sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + 135*135)")
    .Define("E_pi1", "sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + 135*135)")
    .Define("E_pi2", "sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + 135*135)")
    .Define("PX_sum_1", "L0_PX + pi_Xi_PX")
    .Define("PY_sum_1", "L0_PY + pi_Xi_PY")
    .Define("PZ_sum_1", "L0_PZ + pi_Xi_PZ")
    .Define("E_sum_1",  "E_Lambda + E_pi_Xi_but_K")
    .Define("M_Lpi_but_K", "sqrt(E_sum_1*E_sum_1 - PX_sum_1*PX_sum_1 - PY_sum_1*PY_sum_1 - PZ_sum_1*PZ_sum_1)")
    .Define("PX_sum_2", "L0_PX + pi_Xi_PX + pi_Omegac_1_PX + pi_Omegac_2_PX + K_PX")
    .Define("PY_sum_2", "L0_PY + pi_Xi_PY + pi_Omegac_1_PY + pi_Omegac_2_PY + K_PY")
    .Define("PZ_sum_2", "L0_PZ + pi_Xi_PZ + pi_Omegac_1_PZ + pi_Omegac_2_PZ + K_PZ")
    .Define("E_sum_2",  "E_Lambda + E_pi_Xi_but_K + E_pi1 + E_pi2 + E_K_but_pi")
    .Define("M_pipiXiK_but_switch", "sqrt(E_sum_2*E_sum_2 - PX_sum_2*PX_sum_2 - PY_sum_2*PY_sum_2 - PZ_sum_2*PZ_sum_2)")
    .Define("E_pi1_butK", "sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + 494*494)")
    .Define("E_pi2_butK", "sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + 494*494)")
    .Define("E_K", "sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + 494*494)")
    .Define("PX_sum_3", "pi_Omegac_1_PX + K_PX")
    .Define("PX_sum_4", "pi_Omegac_2_PX + K_PX")
    .Define("PY_sum_3", "pi_Omegac_1_PY + K_PY")
    .Define("PY_sum_4", "pi_Omegac_2_PY + K_PY")
    .Define("PZ_sum_3", "pi_Omegac_1_PZ + K_PZ")
    .Define("PZ_sum_4", "pi_Omegac_2_PZ + K_PZ")
    .Define("E_sum_3", "E_pi1_butK + E_K")
    .Define("E_sum_4", "E_pi2_butK + E_K")
    .Define("M_pi1K_but_KK", "sqrt(E_sum_3*E_sum_3 - PX_sum_3*PX_sum_3 - PY_sum_3*PY_sum_3 - PZ_sum_3*PZ_sum_3)")
    .Define("M_pi2K_but_KK", "sqrt(E_sum_4*E_sum_4 - PX_sum_4*PX_sum_4 - PY_sum_4*PY_sum_4 - PZ_sum_4*PZ_sum_4)"))

print('Filter abgeschlossen')

#damit pd shcneller lädt 
mass_Lpi = df.Take[R.Double_t]("M_Lpi_but_K")
mass_switch = df.Take[R.Double_t]("M_pipiXiK_but_switch")
mass_pi1K = df.Take[R.Double_t]("M_pi1K_but_KK")
mass_pi2K = df.Take[R.Double_t]("M_pi2K_but_KK")


pd_data = pd.DataFrame({'M_Lpi_but_K': mass_Lpi,'M_pipiXiK_but_switch': mass_switch,
    'M_pi1K_but_KK': mass_pi1K,'M_pi2K_but_KK': mass_pi2K})


print('pd ausgeführt')

# plots

def hists(particle, xlabel,filename, redline_value=None, redline_label=None):
    data = pd_data[particle]
    plt.figure()
    plt.hist(data, bins=50, label=f'{name}', color='blue', histtype='step')
    
    if redline_value:
        plt.axvline(redline_value, color='red', linestyle='--', label=redline_label)
    
    plt.xlabel(xlabel)
    plt.ylabel('Häufigkeit')
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(f'Simulation/Plots_zerfall1_{track2}/{filename}')
    plt.close()



# M_Lpi_but_K
hists(particle='M_Lpi_but_K', xlabel=r"$m(\Lambda^0 \pi^-)$ [MeV/$c^2$] (Kaonmasse für pi angenommen)",
    filename='mass_Lpi_but_K.png', redline_value=1672, redline_label=r"$m(\Omega^-)$")

# M_pipiXiK_but_switch #hierbie ist pi_Xi und K massenvertauscht
hists(particle='M_pipiXiK_but_switch', xlabel=r"$m(\Xi^- \pi^+ \pi^+ K^-)$ [MeV/$c^2$] (Massenswitch pi_Xi und K)",
    filename='mass_XipiPiK_but_switch.png', redline_value=2695,redline_label=r"$m(\Omega_c)$")

# M_pi1K_but_KK
hists(particle='M_pi1K_but_KK' ,xlabel=r"$m(\pi^+ K^-)$ [MeV/$c^2$] (Kaonmasse für pi1 angenommen)",
    filename='mass_pi1K_but_KK.png', redline_value=1020, redline_label=r"$m(\phi)$")

# M_pi2K_but_KK
hists(particle='M_pi2K_but_KK', xlabel=r"$m(\pi^+ K^-)$ [MeV/$c^2$] (Kaonmasse für pi2 angenommen)",
    filename='mass_pi2K_but_KK.png', redline_value=1020, redline_label=r"$m(\phi)$")

