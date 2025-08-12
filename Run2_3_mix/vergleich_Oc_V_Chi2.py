import ROOT as R
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
from apd import AnalysisData
from ROOT import RooStats

R.EnableImplicitMT()
R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.WARNING)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

out_dir = "Run2_3_mix"

#------------ Run 2 data DDL ----------------
# datasets1 = AnalysisData("charm", "hyperon_spectroscopy")
# tree_name1 = "TupleOmegac2XiPiKPi_DDL/DecayTree"

# root_files1 = (
#     datasets1(name="data_xipikpi_16_magdown_job") +
#     datasets1(name="data_xipikpi_17_magdown_job") +
#     datasets1(name="data_xipikpi_18_magdown_job") +
#     datasets1(name="data_xipikpi_16_magup_job") +
#     datasets1(name="data_xipikpi_17_magup_job") +
#     datasets1(name="data_xipikpi_18_magup_job"))


# df1 = R.RDataFrame(tree_name1, root_files1)
# df1 = (df1
#     .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")
#     .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")
#     .Filter("Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
#     .Filter("Omegac_DIRA_OWNPV > 0.9995")
#     .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))

# print('Filter Run 2 abgeschlossen')

# columns1 = ["Omegac_ENDVERTEX_CHI2","Omegac_M","K_IPCHI2_OWNPV","pi_Omegac_1_IPCHI2_OWNPV","pi_Omegac_2_IPCHI2_OWNPV"]

# df_data1 = pd.DataFrame(df1.AsNumpy(columns=columns1))
# print('pd1 frame erstellt')
# joblib.dump(df_data1, f"{out_dir}/df_data_run2.joblib")

#gespeicherte Daten direkt nehmen
df_data1 = joblib.load(f"{out_dir}/df_data_run2.joblib")

#----------- Run 3 data DDL --------------
# datasets2 = AnalysisData("charm", "hyperons")

# root_files_24_up_c3 = datasets2(name="hyperons_sprucing24c3_up")
# root_files_24_up_c4 = datasets2(name="hyperons_sprucing24c4_up")
# root_files_24_down_c3 = datasets2(name="hyperons_sprucing24c3_down")
# root_files_24_down_c4 = datasets2(name="hyperons_sprucing24c4_down")
# root_files_24_down_2 = datasets2(name="hyperons_2024_down_2")

# root_files2 = root_files_24_up_c4 + root_files_24_up_c3 + root_files_24_down_c3 + root_files_24_down_c4
# tree_name2= f'Hlt2Charm_Oc0ToXimKmPipPip_DDL/t'
# df2 = R.ROOT.RDataFrame(tree_name2, root_files2)

# df2 = df2.Filter("abs(Oc_M - 2695) < 100 && Oc_PT > 2000")\
#        .Filter("K_PT > 400 && pi0_PT > 250 && pi1_PT > 250 && Xi_PT > 1000")\
#        .Filter("Oc_OWNPVIP < 0.1 && Oc_OWNPVIPCHI2 < 9")\
#        .Filter("Oc_OWNPVDIRA > 0.9995")\
#        .Filter("abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10")

# print('Filter Run 3 abgeschlossen')

# columns2 = ["Oc_VCHI2DOF","Oc_M","K_MINIPCHI2","pi0_MINIPCHI2","pi1_MINIPCHI2"]

# df_data2 = pd.DataFrame(df2.AsNumpy(columns=columns2))
# print('pd2 frame erstellt')
# joblib.dump(df_data2, f"{out_dir}/df_data_run3.joblib")

#gespeicherte Daten direkt nehmen
df_data2 = joblib.load(f"{out_dir}/df_data_run3.joblib")

#------- Verteilungen im plot vergleichen-----

# plots

bins = 60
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

def vergleiche(variable1, variable2, name):
    _, (l_1, r_1) = interval(df_data1[variable1], 0.95)
    _, (l_2, r_2) = interval(df_data2[variable2], 0.95)
    l= min(l_1,l_2)
    r= max(r_1,r_2)
    bins = np.linspace(l, r, 60)

    plt.figure()
    plt.hist(df_data1[variable1], bins=bins, label=f'Run2_{variable1}', color='blue', histtype='step', density= True)
    plt.hist(df_data2[variable2], bins=bins, label=f'Run3_{variable2}', color='orange', histtype='step', density= True)
    plt.ylabel('Dichte')
    plt.legend()
    plt.tight_layout()
    plt.savefig(name)
    plt.close()

vergleiche("Omegac_ENDVERTEX_CHI2","Oc_VCHI2DOF",f'{out_dir}/Omegac_V_Chi2_DOF.png')

#hier mal 4
plt.figure()
plt.hist(df_data1["Omegac_ENDVERTEX_CHI2"], bins=bins,range=(0,30), label=f'Run2_Omegac_ENDVERTEX_CHI2', color='blue', histtype='step', density= True)
plt.hist(df_data2["Oc_VCHI2DOF"]*4, bins=bins,range=(0,30), label=f'Run3_Oc_VCHI2DOF*4', color='orange', histtype='step', density= True)
plt.ylabel('Dichte')
plt.legend()
plt.tight_layout()
plt.savefig(f'{out_dir}/Omegac_V_Chi2.png')
plt.close()

vergleiche("Omegac_M","Oc_M",f'{out_dir}/Omegac_M.png')
vergleiche("K_IPCHI2_OWNPV","K_MINIPCHI2",f'{out_dir}/K_IPCHI2.png')
vergleiche("pi_Omegac_1_IPCHI2_OWNPV","pi0_MINIPCHI2",f'{out_dir}/pi1_IPCHI2.png')
vergleiche("pi_Omegac_2_IPCHI2_OWNPV","pi1_MINIPCHI2",f'{out_dir}/pi2_IPCHI2.png')

from scipy.stats import ks_2samp

from scipy.stats import ks_2samp

def ks_test(var1, var2):
    D, p = ks_2samp(df_data1[var1], df_data2[var2])
    print(f"KS-Test {var1} und {var2}: D = {D:.3f}, p = {p:.3f}")

# KS-Tests für alle verglichenen Variablen
ks_test("Omegac_ENDVERTEX_CHI2", "Oc_VCHI2DOF")
ks_test("Omegac_M", "Oc_M")
ks_test("K_IPCHI2_OWNPV", "K_MINIPCHI2")
ks_test("pi_Omegac_1_IPCHI2_OWNPV", "pi0_MINIPCHI2")
ks_test("pi_Omegac_2_IPCHI2_OWNPV", "pi1_MINIPCHI2")


