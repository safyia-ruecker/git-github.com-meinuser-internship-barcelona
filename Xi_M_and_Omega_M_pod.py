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


#funktion zum Filtern gültiger Dateien bei zerfall 2 DDD 
def get_valid_files(filelist, tree_name):
    valid = []
    for path in filelist:
        try:
            f = R.TFile.Open(path)
            if f and not f.IsZombie() and f.Get(tree_name):
                valid.append(path)
            f.Close()
        except:
            continue
    return valid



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


    df = R.ROOT.RDataFrame(tree_name, root_files)

    #podolanski cuts Xi
    alpha0     = 0.701385
    r_alpha    = 0.211109
    p_star     = 139.5124
    tolerance  = 0.2

    if track2 == "DDD":
        df= df.Define("PX_m", "Xi_PX").Define("PY_m", "Xi_PY").Define("PZ_m", "Xi_PZ") \
        .Define("PX1", "L0_PX").Define("PY1", "L0_PY").Define("PZ1", "L0_PZ") \
        .Define("PX2", "pi_Xi_PX").Define("PY2", "pi_Xi_PY").Define("PZ2", "pi_Xi_PZ") \
        .Define("P_m_b", "sqrt(PX_m*PX_m + PY_m*PY_m + PZ_m*PZ_m)") \
        .Define("nx", "PX_m / P_m_b").Define("ny", "PY_m / P_m_b").Define("nz", "PZ_m / P_m_b") \
        .Define("pL1", "PX1*nx + PY1*ny + PZ1*nz").Define("pL2", "PX2*nx + PY2*ny + PZ2*nz") \
        .Define("denom", "pL1 + pL2").Filter("denom != 0") \
        .Define("alpha", "(pL1 - pL2) / denom") \
        .Define("tx1", "PX1 - pL1*nx").Define("ty1", "PY1 - pL1*ny").Define("tz1", "PZ1 - pL1*nz") \
        .Define("tx2", "PX2 - pL2*nx").Define("ty2", "PY2 - pL2*ny").Define("tz2", "PZ2 - pL2*nz") \
        .Define("pt1", "sqrt(tx1*tx1 + ty1*ty1 + tz1*tz1)").Define("pt2", "sqrt(tx2*tx2 + ty2*ty2 + tz2*tz2)") \
        .Define("pT", "pt1 < pt2 ? pt1 : pt2") \
        .Define("ellipse_val", f"pow(alpha - {alpha0}, 2) / pow({r_alpha}, 2) + pow(pT, 2) / pow({p_star}, 2)") \
        .Filter(f"ellipse_val >= {1 - tolerance} && ellipse_val <= {1 + tolerance}") \

    print('Filter abgeschlossen')
    mass_data = df.Take[R.Double_t]("Xi_M")
    pd_data = pd.DataFrame({'Xi_M': mass_data})
    


elif decay == '2':
    # root_files_17_d = datasets(name="data_omegapipipi_17_magdown_job")
    # root_files_18_d = datasets(name="data_omegapipipi_18_magdown_job")
    # root_files_16_d = datasets(name="data_omegapipipi_16_magdown_job")
    root_files_17_u = datasets(name="data_omegapipipi_17_magup_job")
    # root_files_18_u = datasets(name="data_omegapipipi_18_magup_job")
    #root_files_16_u = datasets(name="data_omegapipipi_16_magup_job")
    root_files=root_files_17_u
    #root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

    print('len_files (gesamt):', len(root_files))
    name = f'{track2}_161718ud'

    tree_name = f'TupleOmegac2OmegaPiPiPi_{track2}/DecayTree'

    print('len_files:', len(root_files))

    # Dateien ohne DDD tree weg in dem Fall
    if track2 == "DDD":
        root_files = get_valid_files(root_files, tree_name)

    df = R.ROOT.RDataFrame(tree_name,  root_files)\

    #podolanski cuts Omega
    alpha0     = 0.3578799
    r_alpha    = 0.2525560
    p_star     = 211.19364
    tolerance  = 0.01

    if track2 == "DDD":
        df = df.Define("PX_m", "Omega_PX").Define("PY_m", "Omega_PY").Define("PZ_m", "Omega_PZ") \
            .Define("PX1", "L0_PX").Define("PY1", "L0_PY").Define("PZ1", "L0_PZ") \
            .Define("PX2", "K_PX").Define("PY2", "K_PY").Define("PZ2", "K_PZ") \
            .Define("P_m_b", "sqrt(PX_m*PX_m + PY_m*PY_m + PZ_m*PZ_m)") \
            .Define("nx", "PX_m / P_m_b").Define("ny", "PY_m / P_m_b").Define("nz", "PZ_m / P_m_b") \
            .Define("pL1", "PX1*nx + PY1*ny + PZ1*nz").Define("pL2", "PX2*nx + PY2*ny + PZ2*nz") \
            .Define("denom", "pL1 + pL2").Filter("denom != 0") \
            .Define("alpha", "(pL1 - pL2) / denom") \
            .Define("tx1", "PX1 - pL1*nx").Define("ty1", "PY1 - pL1*ny").Define("tz1", "PZ1 - pL1*nz") \
            .Define("tx2", "PX2 - pL2*nx").Define("ty2", "PY2 - pL2*ny").Define("tz2", "PZ2 - pL2*nz") \
            .Define("pt1", "sqrt(tx1*tx1 + ty1*ty1 + tz1*tz1)").Define("pt2", "sqrt(tx2*tx2 + ty2*ty2 + tz2*tz2)") \
            .Define("pT", "pt1 < pt2 ? pt1 : pt2") \
            .Define("ellipse_val", f"pow(alpha - {alpha0}, 2) / pow({r_alpha}, 2) + pow(pT, 2) / pow({p_star}, 2)") \
            .Filter(f"ellipse_val >= {1 - tolerance} && ellipse_val <= {1 + tolerance}") \



    print('Filter abgeschlossen')
    mass_data = df.Take[R.Double_t]("Omega_M")
    pd_data = pd.DataFrame({'Omega_M': mass_data})

elif decay == '3':
    root_files_17_d = datasets(name="data_xikspi_17_magdown_job")
    root_files_18_d = datasets(name="data_xikspi_18_magdown_job")
    root_files_16_d = datasets(name="data_xikspi_16_magdown_job")
    root_files_17_u = datasets(name="data_xikspi_17_magup_job")
    root_files_18_u = datasets(name="data_xikspi_18_magup_job")
    root_files_16_u = datasets(name="data_xikspi_16_magup_job")
    root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u
    print('len_files (gesamt):', len(root_files))
    tree_name = f'TupleOmegac2XiKs0Pi_{track2}_{track1}/DecayTree'
    name = f'{track2}_{track1}_161718ud'


    df = R.ROOT.RDataFrame(tree_name, root_files) \

    #podolanski cuts Xi
    alpha0     = 0.701385
    r_alpha    = 0.211109
    p_star     = 139.5124
    tolerance  = 0.05

    if track2 == "DDD":
        df= df.Define("PX_m", "Xi_PX").Define("PY_m", "Xi_PY").Define("PZ_m", "Xi_PZ") \
        .Define("PX1", "L0_PX").Define("PY1", "L0_PY").Define("PZ1", "L0_PZ") \
        .Define("PX2", "pi_Xi_PX").Define("PY2", "pi_Xi_PY").Define("PZ2", "pi_Xi_PZ") \
        .Define("P_m_b", "sqrt(PX_m*PX_m + PY_m*PY_m + PZ_m*PZ_m)") \
        .Define("nx", "PX_m / P_m_b").Define("ny", "PY_m / P_m_b").Define("nz", "PZ_m / P_m_b") \
        .Define("pL1", "PX1*nx + PY1*ny + PZ1*nz").Define("pL2", "PX2*nx + PY2*ny + PZ2*nz") \
        .Define("denom", "pL1 + pL2").Filter("denom != 0") \
        .Define("alpha", "(pL1 - pL2) / denom") \
        .Define("tx1", "PX1 - pL1*nx").Define("ty1", "PY1 - pL1*ny").Define("tz1", "PZ1 - pL1*nz") \
        .Define("tx2", "PX2 - pL2*nx").Define("ty2", "PY2 - pL2*ny").Define("tz2", "PZ2 - pL2*nz") \
        .Define("pt1", "sqrt(tx1*tx1 + ty1*ty1 + tz1*tz1)").Define("pt2", "sqrt(tx2*tx2 + ty2*ty2 + tz2*tz2)") \
        .Define("pT", "pt1 < pt2 ? pt1 : pt2") \
        .Define("ellipse_val", f"pow(alpha - {alpha0}, 2) / pow({r_alpha}, 2) + pow(pT, 2) / pow({p_star}, 2)") \
        .Filter(f"ellipse_val >= {1 - tolerance} && ellipse_val <= {1 + tolerance}") \

    print('Filter abgeschlossen')
    mass_data = df.Take[R.Double_t]("Xi_M")
    pd_data = pd.DataFrame({'Xi_M': mass_data})



print('pd ausgeführt')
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
    plt.hist(data, bins=bins, label=f'{name} t=1%', color='blue', histtype='step')
    plt.xlabel(f'{particle} {unit}')
    plt.ylabel('Häufigkeit')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Plots_zerfall{decay}/{particle}_{name}_t1.png')
    plt.close()


if decay == '1':
    hists('Xi_M','[MeV/$c^2$]')
elif decay == '2':
    hists('Omega_M','[MeV/$c^2$]')
elif decay == '3':
    hists('Xi_M','[MeV/$c^2$]')