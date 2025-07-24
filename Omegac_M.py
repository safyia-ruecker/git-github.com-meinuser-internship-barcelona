import ROOT as R
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

# Create an ArgumentParser object
parser = argparse.ArgumentParser(description="Plot Omegac_M")
parser.add_argument("-tt", "--track_type1", help="Specify the track type1 (LL, DD)")
parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL, DDD)")
parser.add_argument("-d", "--decay_type", help="ZSpecify the decay type (1, 2, 3)")
args = parser.parse_args()

track_types1 = ['LL', 'DD']
track_types2 = ['LLL', 'DDL', 'DDD']

track1 = args.track_type1
track2 = args.track_type2
decay = args.decay_type


if decay == '1':
    tree_name = f'TupleOmegac2XiPiKPi_{track2}/DecayTree'
    root_file= '00229336_00000001_1.hyperons.root'
    name = f'{track2}'

    variablen=['Omegac_M','Xi_M','L0_M','Omegac_PT','pi_Omegac_1_PT','pi_Omegac_2_PT','K_PT','Omegac_ENDVERTEX_CHI2','K_IPCHI2_OWNPV',
    'pi_Omegac_1_IPCHI2_OWNPV','pi_Omegac_2_IPCHI2_OWNPV','Omegac_FDCHI2_OWNPV','Xi_FDCHI2_OWNPV','pi_Omegac_1_ProbNNpi','pi_Omegac_1_ProbNNk',
    'pi_Omegac_2_ProbNNpi','pi_Omegac_2_ProbNNk','K_ProbNNk','K_ProbNNpi','Omegac_DIRA_OWNPV']

    # df = R.ROOT.RDataFrame(tree_name, root_file).Filter('abs(Omegac_M-2695)<50 && Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350') \
    # .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9') \
    # .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15') \
    # .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4') \
    # .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

    df = R.ROOT.RDataFrame(tree_name, root_file) \
    .Filter('abs(Omegac_M-2695)<50 && Omegac_PT>1100 && K_PT>200 && pi_Omegac_1_PT>200 && pi_Omegac_2_PT>200') \
    .Filter('abs(Xi_M-1321)<30 && abs(L0_M-1115)<25 && Omegac_ENDVERTEX_CHI2 < 11') \
    .Filter('K_IPCHI2_OWNPV>1.7 && pi_Omegac_1_IPCHI2_OWNPV>1.2 && pi_Omegac_2_IPCHI2_OWNPV>1.2 && Omegac_FDCHI2_OWNPV>7') \
    .Filter('Xi_FDCHI2_OWNPV>25 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.3 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.2') \
    .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.1 && Omegac_DIRA_OWNPV > 0.9999')

elif decay == '2':
    tree_name = f'TupleOmegac2OmegaPiPiPi_{track2}/DecayTree'
    root_files = ['/eos/user/s/sruecker/00229326_00000004_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000003_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000007_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000006_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000005_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000002_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000009_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000010_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000008_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000011_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000001_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000015_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000020_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000012_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000023_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000035_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000017_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000016_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000029_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000022_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000028_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000027_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000038_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000031_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000030_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000014_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000024_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000019_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000039_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000026_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000046_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000025_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000037_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000013_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000044_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000036_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000043_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000045_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000021_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000041_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000040_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000050_1.hyperons.root', '/eos/user/s/sruecker/00229326_00000042_1.hyperons.root']
    name = f'{track2}'
    variablen = ['Omegac_M']
    df = R.ROOT.RDataFrame(tree_name, root_files)

elif decay == '3':
    tree_name = f'TupleOmegac2XiKs0Pi_{track2}_{track1}/DecayTree'
    root_file = '00239778_00000001_1.hyperons.root'
    name = f'{track2}_{track1}'
    variablen = ['Omegac_M']
    df = R.ROOT.RDataFrame(tree_name, root_file)

else:
    raise ValueError("Ungültiger Zerfall angegeben")


pd_data = pd.DataFrame(df.AsNumpy(columns=variablen))

# Plotfunktion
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
    plt.savefig(f'Plots_zerfall{decay}/{particle}_{name}.pdf')
    plt.close()

hists('Omegac_M', '[MeV/$c^2$]')
