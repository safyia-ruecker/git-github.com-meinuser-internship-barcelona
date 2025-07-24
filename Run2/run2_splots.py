import ROOT as R
from ROOT import std
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from apd import AnalysisData
from ROOT import RooStats

#R.ROOT.EnableImplicitMT()
R.EnableImplicitMT() 

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

parser = argparse.ArgumentParser(description="Plot Omegac_M")
parser.add_argument("-tt", "--track_type1", help="Specify the track type1 (LL, DD)")
parser.add_argument("-ttt", "--track_type2", help="Specify the track type2 (LLL, DDL)")
parser.add_argument("-d", "--decay_type", help="Specify the decay type (1, 2, 3)")
args = parser.parse_args()

track1 = args.track_type1
track2 = args.track_type2
decay = args.decay_type

# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")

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

    df = R.ROOT.RDataFrame(tree_name, root_files)\
    .Filter('abs(Omegac_M-2695)<50 && Omegac_PT>2000 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350')\
    .Filter('abs(Xi_M-1321)<10 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9')\
    .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15')\
    .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.8 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.8')\
    .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.7 && Omegac_DIRA_OWNPV > 0.9999')

    name = f'{track2}'

#alte Filter:
    # .Filter('abs(Omegac_M-2695)<50 && Omegac_PT>1500 && K_PT>400 && pi_Omegac_1_PT>350 && pi_Omegac_2_PT>350')\
    # .Filter('abs(Xi_M-1321)<15 && abs(L0_M-1115)<10 && Omegac_ENDVERTEX_CHI2 < 9')\
    # .Filter('K_IPCHI2_OWNPV>2.4 && pi_Omegac_1_IPCHI2_OWNPV>1.9 && pi_Omegac_2_IPCHI2_OWNPV>1.9 && Omegac_FDCHI2_OWNPV>15')\
    # .Filter('Xi_FDCHI2_OWNPV>30 && pi_Omegac_1_ProbNNpi*(1-pi_Omegac_1_ProbNNk)>0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk)>0.4')\
    # .Filter('K_ProbNNk*(1-K_ProbNNpi)>0.25 && Omegac_DIRA_OWNPV > 0.9999')

elif decay == '2':
    root_files_17_d = datasets(name="data_omegapipipi_17_magdown_job")
    root_files_18_d = datasets(name="data_omegapipipi_18_magdown_job")
    root_files_16_d = datasets(name="data_omegapipipi_16_magdown_job")
    root_files_17_u = datasets(name="data_omegapipipi_17_magup_job")
    root_files_18_u = datasets(name="data_omegapipipi_18_magup_job")
    root_files_16_u = datasets(name="data_omegapipipi_16_magup_job")
    root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

    print('len_files (gesamt):', len(root_files))
    # Dateien ohne DDD tree weg (2016)
    if track2 == "DDD":
        root_files = root_files_17_d+root_files_18_d+root_files_17_u+root_files_18_u

    tree_name = f'TupleOmegac2OmegaPiPiPi_{track2}/DecayTree'

    df = R.ROOT.RDataFrame(tree_name, root_files)\
    .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
    .Filter('pi_Omegac_1_PT > 350 && pi_Omegac_2_PT > 350 && pi_mi_Omegac_PT > 350') \
    .Filter('abs(Omega_M - 1672) < 15 && abs(L0_M - 1115) < 10 && Omegac_ENDVERTEX_CHI2 < 9') \
    .Filter('pi_Omegac_1_IPCHI2_OWNPV > 1.9 && pi_Omegac_2_IPCHI2_OWNPV > 1.9 && pi_mi_Omegac_IPCHI2_OWNPV > 1.9') \
    .Filter('Omegac_FDCHI2_OWNPV > 15 && Omega_FDCHI2_OWNPV > 30') \
    .Filter('pi_Omegac_1_ProbNNpi*(1 - pi_Omegac_1_ProbNNk) > 0.4 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk) > 0.4') \
    .Filter('pi_mi_Omegac_ProbNNpi*(1 - pi_mi_Omegac_ProbNNk) > 0.4 && Omegac_DIRA_OWNPV > 0.9999') 

    name = f'{track2}'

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

    df = R.ROOT.RDataFrame(tree_name, root_files) \
    .Filter('abs(Omegac_M - 2695) < 50 && Omegac_PT > 1500') \
    .Filter('pi_Omegac_PT > 350 && pi_Omegac_IPCHI2_OWNPV > 1') \
    .Filter('KS0_PT > 400 && KS0_IPCHI2_OWNPV > 1.4 ') \
    .Filter('abs(KS0_M - 497.6) < 25 && KS0_ENDVERTEX_CHI2<9') \
    .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10 && Xi_FDCHI2_OWNPV > 25') \
    .Filter('pi_Omegac_ProbNNpi * (1 - pi_Omegac_ProbNNk) > 0.4') \
    .Filter('Omegac_ENDVERTEX_CHI2 < 9 && Omegac_FDCHI2_OWNPV > 15 && Omegac_DIRA_OWNPV > 0.9999')

    name = f'{track2}_{track1}'

print('Filter abgeschlossen')

#K_M = 493.677 
#pi_M = 139.57039


#inavariante Masse Oc_M je nach zerfall

if decay == "1":       
    df = (df
        .Define("E_Xi" ,  "sqrt(Xi_PX*Xi_PX   + Xi_PY*Xi_PY   + Xi_PZ*Xi_PZ   + Xi_M*Xi_M)")
        .Define("E_K"  ,  f"sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + K_M*K_M)")
        .Define("pi1_P", f"sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ)")
        .Define("pi2_P", f"sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ)")
        .Define("E_pi1", f"sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + pi_Omegac_1_M*pi_Omegac_1_M)")
        .Define("E_pi2", f"sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + pi_Omegac_2_M*pi_Omegac_2_M)")
        .Define("PX_tot", "Xi_PX + K_PX  + pi_Omegac_2_PX") #+ pi_Omegac_2_PX
        .Define("PY_tot", "Xi_PY + K_PY  + pi_Omegac_2_PY") #+ pi_Omegac_2_PY
        .Define("PZ_tot", "Xi_PZ + K_PZ  + pi_Omegac_2_PZ") #+ pi_Omegac_2_PZ
        .Define("E_tot" , "E_Xi + E_K  + E_pi2") #+ E_pi2
        .Define("M_inv","(sqrt(pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) - Xi_M + 1321.71)"))


elif decay == "2":        
    df = (df
        .Define("E_O",   "sqrt(Omega_PX*Omega_PX + Omega_PY*Omega_PY + Omega_PZ*Omega_PZ + Omega_M*Omega_M)")
        .Define("E_pim", f"sqrt(pi_mi_Omegac_PX*pi_mi_Omegac_PX + pi_mi_Omegac_PY*pi_mi_Omegac_PY + pi_mi_Omegac_PZ*pi_mi_Omegac_PZ + pi_mi_Omegac_M*pi_mi_Omegac_M)")
        .Define("E_pi1", f"sqrt(pi_Omegac_1_PX*pi_Omegac_1_PX + pi_Omegac_1_PY*pi_Omegac_1_PY + pi_Omegac_1_PZ*pi_Omegac_1_PZ + pi_Omegac_1_M*pi_Omegac_1_M)")
        .Define("E_pi2", f"sqrt(pi_Omegac_2_PX*pi_Omegac_2_PX + pi_Omegac_2_PY*pi_Omegac_2_PY + pi_Omegac_2_PZ*pi_Omegac_2_PZ + pi_Omegac_2_M*pi_Omegac_2_M)")
        .Define("PX_tot","Omega_PX + pi_mi_Omegac_PX + pi_Omegac_1_PX ") #+ pi_Omegac_2_PX
        .Define("PY_tot","Omega_PY + pi_mi_Omegac_PY + pi_Omegac_1_PY ") #+ pi_Omegac_2_PY
        .Define("PZ_tot","Omega_PZ + pi_mi_Omegac_PZ + pi_Omegac_1_PZ ") #+ pi_Omegac_2_PZ
        .Define("E_tot" ,"E_O + E_pim + E_pi1 ") #+ E_pi2
        .Define("M_inv", "(sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) -Omega_M + 1672.45 )"))

elif decay == "3":       
    df = (df
        .Define("E_Xi", "sqrt(Xi_PX*Xi_PX + Xi_PY*Xi_PY + Xi_PZ*Xi_PZ + Xi_M*Xi_M)")
        .Define("E_KS", "sqrt(KS0_PX*KS0_PX + KS0_PY*KS0_PY + KS0_PZ*KS0_PZ + KS0_M*KS0_M)")
        .Define("E_pi", f"sqrt(pi_Omegac_PX*pi_Omegac_PX + pi_Omegac_PY*pi_Omegac_PY + pi_Omegac_PZ*pi_Omegac_PZ + pi_Omegac_M*pi_Omegac_M)")
        .Define("PX_tot", "Xi_PX + KS0_PX ") #+ pi_Omegac_PX
        .Define("PY_tot", "Xi_PY + KS0_PY ") #+ pi_Omegac_PY
        .Define("PZ_tot", "Xi_PZ + KS0_PZ ") #+ pi_Omegac_PZ
        .Define("E_tot" , "E_Xi + E_KS0 ") #+ E_pi
        .Define("M_inv", "(sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) -Xi_M +1321.71 )"))

variablen = ["Omegac_M", "M_inv"]
snapshot_file = f"snapshot_{name}_run2.root"
df.Snapshot("DecayTree", snapshot_file, std.vector('string')(variablen))
print('snapshot gemacht')

#fit Oc_M
mass     = 2695
x_mass   = R.RooRealVar("Omegac_M",      "Ωc mass",       mass-30, mass+30)
x_mass_inv = R.RooRealVar("M_inv",  "Ωc mass (inv)", 2000, 2600)   


f         = R.TFile.Open(snapshot_file)
tree      = f.Get("DecayTree")
vars_set  = R.RooArgSet(x_mass, x_mass_inv)
RDS_data  = R.RooDataSet("data", "data", tree, vars_set)

mean = R.RooRealVar("mean", "mean", mass, mass - 25, mass + 25)
sigma = R.RooRealVar("sigmaLR", "sigmaLR", 5, 0.1, 30)
Gaussian = R.RooGaussian('Gaussian', 'Gaussian', x_mass, mean, sigma)

c1 = R.RooRealVar("c1", "Constant term", 0, -1, +1)
Chebychev = R.RooChebychev("bkg_model", "Background Model", x_mass, R.RooArgList(c1))

entries_data = RDS_data.sumEntries()
sig_yield = R.RooRealVar("N_{sig}", "Signal yield", entries_data * 0.2, 0, 1.2 * entries_data)
bkg_yield = R.RooRealVar("N_{bkg}", "Background yield", entries_data * 0.8, 0, 1.2 * entries_data)
model = R.RooAddPdf("model", "model", R.RooArgList(Gaussian, Chebychev), R.RooArgList(sig_yield, bkg_yield))

results = model.fitTo(RDS_data, R.RooFit.Save(True))
results.Print()
#--------------------------------- ab hier splots -------------------------------------------------
# sweights 
sData = RooStats.SPlot("sData", "sData", RDS_data, model, R.RooArgList(sig_yield, bkg_yield)) #fügt gewichte sweight als neue spalte in den RDS_data hinzu:"N_{sig}_sw" 

print("sWeights hinzugefügt.")

#pd
masses_inv=[]
weights=[]  #vom signal
bkg_weights=[]
weight_sum=[]

for i in range(RDS_data.numEntries()):
    obs = RDS_data.get(i)
    sig_w = obs.getRealValue("N_{sig}_sw")
    bkg_w = obs.getRealValue("N_{bkg}_sw")

    masses_inv.append(obs.getRealValue("M_inv"))
    weights.append(sig_w)        
    bkg_weights.append(bkg_w)
    weight_sum.append(sig_w + bkg_w)

pd_sweight = pd.DataFrame({
    'M_inv': masses_inv,
    'w_sig' : weights,         
    'w_bkg': bkg_weights,
    'w_sum': weight_sum})

print("Min/Max w_sum:", pd_sweight.w_sum.min(), pd_sweight.w_sum.max())
print("pd durchgeführt")

#hist der summe der weights (solte um 1 liegen)
plt.figure()
plt.hist(pd_sweight["w_sum"], bins=50, histtype='step')
plt.xlabel("w_sig  +  w_bkg")
plt.ylabel("Ereignisse")
plt.title("Verteilung der Summe der sWeights")
plt.tight_layout()
plt.savefig(f'Run2/zerfall{decay}/wSum_{name}.png')
plt.close()

#--------------------------------------------------------

# plots

def hists_weighted(particle, pd_s):
    data = pd_s[particle]
    weights = pd_s["w_sig"]
    bins = np.linspace(1930, 2570, 50) #das hier je nach zerfall anpassen (ca 1930 für zerfall 1,2) und 1810 für 3
    
    plt.figure()
    plt.hist(data, bins=bins, weights=weights, label=f'{name} (s_weighted)', color='green', histtype='step')
    if decay == "1":
        xlabel = r'$m(\Xi^{-}\,\pi^{+},K^{-}) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]'
    elif decay == "2":
        xlabel = r'$m(\Omega^{-}\,\pi^{+},\pi^{-}) - m(\Omega^{-}) + 1672.45$ [MeV/$c^2$]'
    elif decay == "3":
        xlabel = r'$m(\Xi^{-}\,K^0_s) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]'
    plt.xlabel(xlabel) #hier label ändern bei anderem Zerfall 
    plt.ylabel('Gewichtete Häufigkeit')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Run2/zerfall{decay}/{particle}_{name}_sweighted.png')
    plt.close()


hists_weighted('M_inv', pd_sweight)