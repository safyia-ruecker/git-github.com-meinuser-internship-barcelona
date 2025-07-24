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


datasets = AnalysisData("charm", "hyperons")


root_files_24_up_c3 = datasets(name="hyperons_sprucing24c3_up")
root_files_24_up_c4 = datasets(name="hyperons_sprucing24c4_up")
root_files_24_down_c3 = datasets(name="hyperons_sprucing24c3_down")
root_files_24_down_c4 = datasets(name="hyperons_sprucing24c4_down")
root_files_24_down_2 = datasets(name="hyperons_2024_down_2")


if decay == "1":
    root_files = root_files_24_up_c4 + root_files_24_up_c3 + root_files_24_down_c3 + root_files_24_down_c4
    tree_name= f'Hlt2Charm_Oc0ToXimKmPipPip_{track2}/t'
    df = R.ROOT.RDataFrame(tree_name, root_files)
    print('len_files:', len(root_files))
elif decay == "2":
    root_files = root_files_24_up_c4 + root_files_24_up_c3 + root_files_24_down_c3 + root_files_24_down_c4
    tree_name= f'Hlt2Charm_Oc0ToOmPimPipPip_{track2}/t'
    df = R.ROOT.RDataFrame(tree_name, root_files)
    print('len_files:', len(root_files))

elif decay == "3":
    files_other = (root_files_24_up_c4 + root_files_24_up_c3 +root_files_24_down_c3 + root_files_24_down_c4)
    files_down2 = root_files_24_down_2

    tree_other  = f"Hlt2Charm_Xic0Oc0ToXimKsPip_{track2}{track1}/t"
    tree_down2  = f"Hlt2Charm_Oc0ToXimKsPip_{track2}{track1}/t"

    alias_other = {"Oc_M": "Xic_M","Oc_PT":"Xic_PT","pi_MINIPCHI2":"pi_OWNPVIPCHI2","Oc_VCHI2DOF": "Xic_VCHI2DOF",
    "Oc_OWNPVFDCHI2" : "Xic_OWNPVFDCHI2", "Oc_OWNPVDIRA": "Xic_OWNPVDIRA"}

    tmp1 = "tmp_other.root"
    tmp2 = "tmp_down2.root"
    if files_other:
        df_other = R.ROOT.RDataFrame(tree_other, files_other)
        for new, old in alias_other.items():
            if new not in df_other.GetColumnNames():
                df_other = df_other.Define(new, old)
        df_other.Snapshot("DecayTree", tmp1)
    if files_down2:
        df_down2 = R.ROOT.RDataFrame(tree_down2, files_down2)
        df_down2.Snapshot("DecayTree", tmp2)

    #zusammen
    snapshot_inputs = []
    if os.path.exists(tmp1): snapshot_inputs.append(tmp1)
    if os.path.exists(tmp2): snapshot_inputs.append(tmp2)

    df = R.ROOT.RDataFrame("DecayTree", snapshot_inputs)
    name = f"{decay}_{track2}{track1}"
    print("len_files:", len(snapshot_inputs))

print('Dateien eingelesen')


if decay == "1":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500 && K_PT > 400 && pi0_PT > 350 && pi1_PT > 350')\
    .Filter('abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10 && Oc_VCHI2DOF < 9')\
    .Filter('K_OWNPVIPCHI2 > 2.4  && pi1_OWNPVIPCHI2 > 1.9 && Oc_OWNPVFDCHI2 > 15')\
    .Filter('Xi_OWNPVFDCHI2 > 30  && pi1_ProbNNpi * (1 - pi1_ProbNNk) > 0.4')\
    .Filter('K_ProbNNk * (1 - K_ProbNNpi) > 0.25 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}"

#&& pi0_OWNPVIPCHI2 > 1.9 und && pi0_ProbNNpi * (1 - pi0_ProbNNk) > 0.4 weggemacht bei Betrachtung nur von pi1
#&& pi0_PT > 350 && pi1_PT > 350

elif decay == "2":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500')\
    .Filter('pi0_PT > 350 && pi1_PT > 350 && pim_PT > 350')\
    .Filter('abs(O_M - 1672) < 15 && abs(L_M - 1115) < 10 && Oc_VCHI2DOF < 9')\
    .Filter('pi0_OWNPVIPCHI2 > 1.9  && pim_OWNPVIPCHI2 > 1.9')\
    .Filter('Oc_OWNPVFDCHI2 > 15 && O_OWNPVFDCHI2 > 30')\
    .Filter('pi0_ProbNNpi*(1 - pi0_ProbNNk) > 0.4 ')\
    .Filter('pim_ProbNNpi*(1 - pim_ProbNNk) > 0.4 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}"

#&& pi1_OWNPVIPCHI2 > 1.9 && pi1_ProbNNpi*(1 - pi1_ProbNNk) > 0.4

elif decay == "3":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500') \
    .Filter('KS_PT > 400 && KS_OWNPVIPCHI2 > 1.4') \
    .Filter('abs(KS_M - 497.6) < 25 && KS_VCHI2DOF < 3') \
    .Filter('abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10 && Xi_OWNPVFDCHI2 > 25') \
    .Filter('Oc_VCHI2DOF < 9 && Oc_OWNPVFDCHI2 > 15 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}{track1}"

#.Filter('pi_PT > 350 && pi_MINIPCHI2 > 1') \
#.Filter('pi_ProbNNpi * (1 - pi_ProbNNk) > 0.4') \

print('Filter abgeschlossen')

K_M = 493.677 
pi_M = 139.57039


#inavariante Masse Oc_M je nach zerfall

if decay == "1":       
    df = (df
        .Define("E_Xi" ,  "sqrt(Xi_PX*Xi_PX   + Xi_PY*Xi_PY   + Xi_PZ*Xi_PZ   + Xi_M*Xi_M)")
        .Define("E_K"  ,  f"sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + {K_M}*{K_M})")
        .Define("pi0_P", f"sqrt(pi0_PX*pi0_PX + pi0_PY*pi0_PY + pi0_PZ*pi0_PZ)")
        .Define("pi1_P", f"sqrt(pi1_PX*pi1_PX + pi1_PY*pi1_PY + pi1_PZ*pi1_PZ)")
        .Define("E_pi0", f"sqrt(pi0_PX*pi0_PX + pi0_PY*pi0_PY + pi0_PZ*pi0_PZ + {pi_M}*{pi_M})")
        .Define("E_pi1", f"sqrt(pi1_PX*pi1_PX + pi1_PY*pi1_PY + pi1_PZ*pi1_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot", "Xi_PX + K_PX  + pi1_PX") #+ pi0_PX
        .Define("PY_tot", "Xi_PY + K_PY  + pi1_PY") #+ pi0_PY
        .Define("PZ_tot", "Xi_PZ + K_PZ  + pi1_PZ") #+ pi0_PZ
        .Define("E_tot" , "E_Xi + E_K  + E_pi1") #+ E_pi0
        .Define("M_inv","(sqrt(pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) - Xi_M + 1321.71)"))


elif decay == "2":        
    df = (df
        .Define("E_O",   "sqrt(O_PX*O_PX + O_PY*O_PY + O_PZ*O_PZ + O_M*O_M)")
        .Define("E_pim", f"sqrt(pim_PX*pim_PX + pim_PY*pim_PY + pim_PZ*pim_PZ + {pi_M}*{pi_M})")
        .Define("E_pi0", f"sqrt(pi0_PX*pi0_PX + pi0_PY*pi0_PY + pi0_PZ*pi0_PZ + {pi_M}*{pi_M})")
        .Define("E_pi1", f"sqrt(pi1_PX*pi1_PX + pi1_PY*pi1_PY + pi1_PZ*pi1_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot","O_PX + pim_PX + pi0_PX ") #+ pi1_PX
        .Define("PY_tot","O_PY + pim_PY + pi0_PY ") #+ pi1_PY
        .Define("PZ_tot","O_PZ + pim_PZ + pi0_PZ ") #+ pi1_PZ
        .Define("E_tot" ,"E_O + E_pim + E_pi0 ") #+ E_pi1
        .Define("M_inv", "(sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) -O_M + 1672.45 )"))

elif decay == "3":       
    df = (df
        .Define("E_Xi", "sqrt(Xi_PX*Xi_PX + Xi_PY*Xi_PY + Xi_PZ*Xi_PZ + Xi_M*Xi_M)")
        .Define("E_KS", "sqrt(KS_PX*KS_PX + KS_PY*KS_PY + KS_PZ*KS_PZ + KS_M*KS_M)")
        .Define("E_pi", f"sqrt(pi_PX*pi_PX + pi_PY*pi_PY + pi_PZ*pi_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot", "Xi_PX + KS_PX ") #+ pi_PX
        .Define("PY_tot", "Xi_PY + KS_PY ") #+ pi_PY
        .Define("PZ_tot", "Xi_PZ + KS_PZ ") #+ pi_PZ
        .Define("E_tot" , "E_Xi + E_KS ") #+ E_pi
        .Define("M_inv", "(sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2)) -Xi_M +1321.71 )"))

variablen = ["Oc_M", "M_inv"]
snapshot_file = f"snapshot_{name}_run3.root"
df.Snapshot("DecayTree", snapshot_file, std.vector('string')(variablen))
print('snapshot gemacht')

#fit Oc_M
mass     = 2695
x_mass   = R.RooRealVar("Oc_M",      "Ωc mass",       mass-30, mass+30)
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

# #hist der summe der weights (solte um 1 liegen)
# plt.figure()
# plt.hist(pd_sweight["w_sum"], bins=50, histtype='step')
# plt.xlabel("w_sig  +  w_bkg")
# plt.ylabel("Ereignisse")
# plt.title("Verteilung der Summe der sWeights")
# plt.tight_layout()
# plt.savefig(f'Run3/Plots_Oc_zerfall{decay}/wSum_{name}.png')
# plt.close()

#--------------------------------------------------------

# plots

def hists_weighted(particle, unit, pd_s):
    data = pd_s[particle]
    weights = pd_s["w_sig"]
    bins = np.linspace(1810, 2570, 50) #das hier je nach zerfall anpassen (ca 1930 für zerfall 1,2) und 1810 für 3
    
    plt.figure()
    plt.hist(data, bins=bins, weights=weights, label=f'{name} (s_weighted)', color='green', histtype='step')
    plt.xlabel(rf'$m(\Xi^{{-}}\,K^{{0}}_s) - m(\Xi^{{-}}) + 1321.71$ {unit}') #hier label ändern bei anderem Zerfall 
    plt.ylabel('Gewichtete Häufigkeit')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Run3/Plots_Oc_zerfall{decay}/{particle}_{name}_sweighted.png')
    plt.close()

#label:
# decay 1: plt.xlabel(rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ {unit}')
# decay 2: plt.xlabel(rf'$m(\Omega^{{-}}\,\pi^{{+}},\pi^{{-}}) - m(\Omega^{{-}}) + 1672.45$ {unit}')
# decay 3: plt.xlabel(rf'$m(\Xi^{{-}}\,K^{{0}}_s) - m(\Xi^{{-}}) + 1321.71$ {unit}')




hists_weighted('M_inv', '[MeV/$c^2$]', pd_sweight)

if decay == "3":
    for tmp in (tmp1, tmp2):
        if os.path.exists(tmp):
            os.remove(tmp)

#---------------- P und PT für pi0 und pi1 ----------------


if decay == "1":
    df1 = (df
           .Define("dP",  "pi0_P  - pi1_P")
           .Define("dPT", "pi0_PT - pi1_PT")
           .Define("dIP", "pi0_OWNPVIP -pi1_OWNPVIP")
           .Define("dIPCHI2", "pi0_OWNPVIPCHI2- pi1_OWNPVIPCHI2")
           .Define("dETA", "pi0_ETA -pi1_ETA"))

    h_dP  = df1.Histo1D(("h_dP",  "Impuls-Differenz #DeltaP;#DeltaP [MeV/c];Häufigkeit", 100, -10000, 10000), "dP")
    h_dPT = df1.Histo1D(("h_dPT", "Transversal-Impuls-Differenz #DeltaPT;#DeltaPT [MeV/c];Häufigkeit", 100, -2000, 2000), "dPT")

    canvas = R.TCanvas("c_diff", "Pion-Impuls-Differenzen", 900, 800)
    canvas.Divide(1, 2, 0.01, 0.01)

    canvas.cd(1)
    h_dP.GetXaxis().SetTitle("#DeltaP [MeV/c]")
    h_dP.Draw("HIST")
    canvas.cd(2)
    h_dPT.GetXaxis().SetTitle("#DeltaPT [MeV/c]")
    h_dPT.Draw("HIST")

    canvas.Update()
    canvas.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/DiffPions_dP_dPT_{name}_raw.png")
    
    #ab hier IP,IPCHI2,ETA jewiels einzelnd 
    h_dIP       = df1.Histo1D(("h_dIP",      "#DeltaIP;#DeltaIP [mm];Häufigkeit",            100, -0.35, 0.35), "dIP")
    h_dIPCHI2   = df1.Histo1D(("h_dIPCHI2",  " #DeltaIP#chi^{2};#DeltaIP#chi^{2};Häufigkeit", 100, -60,  60), "dIPCHI2")
    h_dETA      = df1.Histo1D(("h_dETA",     "#Delta#eta;#Delta#eta;Häufigkeit",             100,  -4,     4), "dETA")

    c_dIP = R.TCanvas("c_dIP", "Pion-IP-Differenz", 700, 600)
    h_dIP.Draw("HIST")
    c_dIP.Update()
    c_dIP.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/DiffPions_dIP_{name}_raw.png")

    c_dIPCHI2 = R.TCanvas("c_dIPCHI2", "Pion-IPChi2-Differenz", 700, 600)
    h_dIPCHI2.Draw("HIST")
    c_dIPCHI2.Update()
    c_dIPCHI2.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/DiffPions_dIPCHI2_{name}_raw.png")

    c_dETA = R.TCanvas("c_dETA", "Pion-ETA-Differenz", 700, 600)
    h_dETA.Draw("HIST")
    c_dETA.Update()
    c_dETA.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/DiffPions_dETA_{name}_raw.png")

if decay == "1":
    arr = df.AsNumpy(["pi0_PX","pi0_PY","pi0_PZ","pi1_PX","pi1_PY","pi1_PZ"])

    pi0_vec = np.column_stack((arr["pi0_PX"], arr["pi0_PY"], arr["pi0_PZ"]))
    pi1_vec = np.column_stack((arr["pi1_PX"], arr["pi1_PY"], arr["pi1_PZ"]))

    #benachbarte events vergleichen: (0,1), (1,2), …
    dp0 = np.linalg.norm(pi0_vec[:-1] - pi1_vec[1:], axis=1)   
    dp1 = np.linalg.norm(pi1_vec[:-1] - pi0_vec[1:], axis=1)

    plt.figure()
    plt.hist(dp0, bins=50,histtype='step', color='blue', alpha=0.6,label=r"$|\vec{p}_{\pi0}^{(i)}-\vec{p}_{\pi1}^{(i+1)}|$")
    plt.hist(dp1, bins=50,histtype='step', color='red', alpha=0.6,label=r"$|\vec{p}_{\pi1}^{(i)}-\vec{p}_{\pi0}^{(i+1)}|$")
    plt.xlabel("Impuls-Differenz [MeV/c]")
    plt.ylabel("Anzahl")
    plt.xlim(0, 80000)
    plt.legend()
    plt.title("Pionen-Vertauschung benachbarter events")
    plt.tight_layout()
    plt.savefig(f"Run3/Plots_Oc_zerfall{decay}/Pionswitch_{name}.png")
    plt.close()


switch = (dp0 == 0) & (dp1 == 0)
n = np.count_nonzero(switch)
print(f"Events mit exakt vertauschten Impulsvektoren Pionen: {n}")

