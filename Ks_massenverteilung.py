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
args = parser.parse_args()

track1 = args.track_type1
track2 = args.track_type2

# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")
variablen = ['L0_M'] #in decay 3 KS0

#decay 3 KS0
# root_files_17_d = datasets(name="data_xikspi_17_magdown_job")
# root_files_18_d = datasets(name="data_xikspi_18_magdown_job")
# root_files_16_d = datasets(name="data_xikspi_16_magdown_job")
# root_files_17_u = datasets(name="data_xikspi_17_magup_job")
# root_files_18_u = datasets(name="data_xikspi_18_magup_job")
# root_files_16_u = datasets(name="data_xikspi_16_magup_job")
# root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u
# print('len_files (gesamt):', len(root_files))
# tree_name = f'TupleOmegac2XiKs0Pi_{track2}_{track1}/DecayTree'
# name = f'{track2}_{track1}_161718ud'

# df = R.ROOT.RDataFrame(tree_name, root_files) \


#deacy 1
root_files_17_d = datasets(name="data_xipikpi_17_magdown_job")

root_files = root_files_17_d

print('len_files (gesamt):', len(root_files))
tree_name = f'TupleOmegac2XiPiKPi_{track2}/DecayTree'
name = f'{track2}_161718ud'

df = R.ROOT.RDataFrame(tree_name, root_files)\


mass_data = df.Take[R.Double_t]("L0_M")
pd_data = pd.DataFrame({'L0_M': mass_data})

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
    plt.hist(data, bins=bins, label=f'{name}', color='blue', histtype='step')
    plt.xlabel(f'{particle} {unit}')
    plt.ylabel('Häufigkeit')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Plots_zerfall1/{particle}_{name}.pdf')
    plt.close()


hists('L0_M', '[MeV/$c^2$]')