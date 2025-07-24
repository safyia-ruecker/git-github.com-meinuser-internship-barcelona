import ROOT as R
from ROOT import std
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from apd import AnalysisData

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

#daten direkt aus apd einlesen

datasets = AnalysisData("charm", "hyperons")
#hyperons_sprucing24c4_up_pfns = datasets(polarity="magup", eventtype="94000000", datatype="2024")
#hyperons_2024_down_2_pfns = datasets(polarity="magdown", eventtype="94000000", datatype="2024")
#print(hyperons_sprucing24c4_up_pfns)
#print(hyperons_2024_down_2_pfns)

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
#tree names
# test=R.TFile.Open(root_files_24_up_c3[0])
# test.ls()
# test.Close()

#df = R.ROOT.RDataFrame('Hlt2Charm_Xic0Oc0ToXimKsPip_DDLLL/t', root_files_24_up_c3)
#df = R.ROOT.RDataFrame('Hlt2Charm_Oc0ToXimKmPipPip_DDL/t', root_files_24_up_c3)
#df = R.ROOT.RDataFrame('Hlt2Charm_Oc0ToXimKmPipPip_DDL/t', root_files_24_up_c3)
#print(df.GetColumnNames())


if decay == "1":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500 && K_PT > 400 && pi0_PT > 350 && pi1_PT > 350')\
    .Filter('abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10 && Oc_VCHI2DOF < 9')\
    .Filter('K_OWNPVIPCHI2 > 2.4  && pi1_OWNPVIPCHI2 > 1.9 && Oc_OWNPVFDCHI2 > 15')\
    .Filter('Xi_OWNPVFDCHI2 > 30 && pi0_ProbNNpi * (1 - pi0_ProbNNk) > 0.4 && pi1_ProbNNpi * (1 - pi1_ProbNNk) > 0.4')\
    .Filter('K_ProbNNk * (1 - K_ProbNNpi) > 0.25 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}"


elif decay == "2":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500')\
    .Filter('pi0_PT > 350 && pi1_PT > 350 && pim_PT > 350')\
    .Filter('abs(O_M - 1672) < 15 && abs(L_M - 1115) < 10 && Oc_VCHI2DOF < 9')\
    .Filter('pi0_OWNPVIPCHI2 > 1.9 && pi1_OWNPVIPCHI2 > 1.9 && pim_OWNPVIPCHI2 > 1.9')\
    .Filter('Oc_OWNPVFDCHI2 > 15 && O_OWNPVFDCHI2 > 30')\
    .Filter('pi0_ProbNNpi*(1 - pi0_ProbNNk) > 0.4 && pi1_ProbNNpi*(1 - pi1_ProbNNk) > 0.4')\
    .Filter('pim_ProbNNpi*(1 - pim_ProbNNk) > 0.4 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}"


elif decay == "3":
    df = df\
    .Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500') \
    .Filter('pi_PT > 350 && pi_MINIPCHI2 > 1') \
    .Filter('KS_PT > 400 && KS_OWNPVIPCHI2 > 1.4') \
    .Filter('abs(KS_M - 497.6) < 25 && KS_VCHI2DOF < 3') \
    .Filter('abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10 && Xi_OWNPVFDCHI2 > 25') \
    .Filter('pi_ProbNNpi * (1 - pi_ProbNNk) > 0.4') \
    .Filter('Oc_VCHI2DOF < 9 && Oc_OWNPVFDCHI2 > 15 && Oc_OWNPVDIRA > 0.9999')
    name = f"{decay}_{track2}{track1}"


print('Filter abgeschlossen')


variablen=["Oc_M"]

snapshot_file = f"snapshot_{name}_run3.root"
df.Snapshot("DecayTree", snapshot_file, std.vector('string')(variablen))
print('snapshot gemacht')

#fit 
mass = 2695
x_range = R.RooRealVar("Oc_M", "Omegac mass", mass - 30, mass + 30)

f = R.TFile.Open(snapshot_file)
tree = f.Get("DecayTree")
RDS_data = R.RooDataSet("data", "data", tree, R.RooArgSet(x_range))

mean = R.RooRealVar("mean", "mean", mass, mass - 25, mass + 25)
sigma = R.RooRealVar("sigmaLR", "sigmaLR", 5, 0.1, 30)
Gaussian = R.RooGaussian('Gaussian', 'Gaussian', x_range, mean, sigma)

c1 = R.RooRealVar("c1", "Constant term", 0, -1, +1)
Chebychev = R.RooChebychev("bkg_model", "Background Model", x_range, R.RooArgList(c1))

entries_data = RDS_data.sumEntries()
sig_yield = R.RooRealVar("N_{sig}", "Signal yield", entries_data * 0.2, 0, 1.2 * entries_data)
bkg_yield = R.RooRealVar("N_{bkg}", "Background yield", entries_data * 0.8, 0, 1.2 * entries_data)
model = R.RooAddPdf("model", "model", R.RooArgList(Gaussian, Chebychev), R.RooArgList(sig_yield, bkg_yield))

results = model.fitTo(RDS_data, R.RooFit.Save(True))
results.Print()


xframe = x_range.frame(R.RooFit.Title(f"Fit Result {track2}"), R.RooFit.Bins(50))
RDS_data.plotOn(xframe, R.RooFit.Name("Data"))
model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name("PDF"))
model.plotOn(xframe, R.RooFit.Components("Gaussian"), R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Signal"))
model.plotOn(xframe, R.RooFit.Components("bkg_model"), R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Background"))

xframe.GetXaxis().SetTitle("#it{m}(#Omega_{c}^{-}) [MeV/#it{c}^{2}]")
bin_width = (x_range.getMax() - x_range.getMin()) / 50
xframe.GetYaxis().SetTitle(f"Candidates/({bin_width:.2f} MeV/#it{{c}}^{{2}})")

c = R.TCanvas("fit_canvas", "Fit Results", 1600, 1000)
xframe.Draw()

legend = R.TLegend(0.2, 0.68, 0.40, 0.86)
legend.SetTextSize(0.04)
legend.AddEntry("Data", "Data", "p")
legend.AddEntry("PDF", "Total Fit", "l")
legend.AddEntry("Signal", "Signal Fit", "l")
legend.AddEntry("Background", "Background Fit", "l")
legend.Draw()

c.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/fit_Oc_M_{name}.png")

#pd
mass_data = df.Take[R.Double_t]("Oc_M")
pd_data = pd.DataFrame({'Oc_M': mass_data})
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
    plt.savefig(f'Run3/Plots_Oc_zerfall{decay}/{particle}_{name}.png')
    plt.close()


hists('Oc_M', '[MeV/$c^2$]')


#---------------- 2d hist Korrelation --------------------------
K_M = 493.677 
pi_M = 139.57039

if decay == "1":       
    df = (df
        .Define("E_Xi" ,  "sqrt(Xi_PX*Xi_PX   + Xi_PY*Xi_PY   + Xi_PZ*Xi_PZ   + Xi_M*Xi_M)")
        .Define("E_K"  ,  f"sqrt(K_PX*K_PX + K_PY*K_PY + K_PZ*K_PZ + {K_M}*{K_M})")
        .Define("E_pi0", f"sqrt(pi0_PX*pi0_PX + pi0_PY*pi0_PY + pi0_PZ*pi0_PZ + {pi_M}*{pi_M})")
        .Define("E_pi1", f"sqrt(pi1_PX*pi1_PX + pi1_PY*pi1_PY + pi1_PZ*pi1_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot", "Xi_PX + K_PX  + pi1_PX") #+ pi0_PX
        .Define("PY_tot", "Xi_PY + K_PY + pi1_PY") #+ pi0_PY 
        .Define("PZ_tot", "Xi_PZ + K_PZ + pi1_PZ") #+ pi0_PZ 
        .Define("E_tot" , "E_Xi + E_K  + E_pi1") #+ E_pi0
        .Define("M_inv", "sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2) )"))

elif decay == "2":        
    df = (df
        .Define("E_O",   "sqrt(O_PX*O_PX + O_PY*O_PY + O_PZ*O_PZ + O_M*O_M)")
        .Define("E_pim", f"sqrt(pim_PX*pim_PX + pim_PY*pim_PY + pim_PZ*pim_PZ + {pi_M}*{pi_M})")
        .Define("E_pi0", f"sqrt(pi0_PX*pi0_PX + pi0_PY*pi0_PY + pi0_PZ*pi0_PZ + {pi_M}*{pi_M})")
        .Define("E_pi1", f"sqrt(pi1_PX*pi1_PX + pi1_PY*pi1_PY + pi1_PZ*pi1_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot","O_PX + pim_PX + pi0_PX + pi1_PX")
        .Define("PY_tot","O_PY + pim_PY + pi0_PY + pi1_PY")
        .Define("PZ_tot","O_PZ + pim_PZ + pi0_PZ + pi1_PZ")
        .Define("E_tot" ,"E_O + E_pim + E_pi0 + E_pi1")
        .Define("M_inv", "sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2) )"))

elif decay == "3":       
    df = (df
        .Define("E_Xi", "sqrt(Xi_PX*Xi_PX + Xi_PY*Xi_PY + Xi_PZ*Xi_PZ + Xi_M*Xi_M)")
        .Define("E_KS", "sqrt(KS_PX*KS_PX + KS_PY*KS_PY + KS_PZ*KS_PZ + KS_M*KS_M)")
        .Define("E_pi", f"sqrt(pi_PX*pi_PX + pi_PY*pi_PY + pi_PZ*pi_PZ + {pi_M}*{pi_M})")
        .Define("PX_tot", "Xi_PX + KS_PX + pi_PX")
        .Define("PY_tot", "Xi_PY + KS_PY + pi_PY")
        .Define("PZ_tot", "Xi_PZ + KS_PZ + pi_PZ")
        .Define("E_tot" , "E_Xi + E_KS + E_pi")
        .Define("M_inv", "sqrt( pow(E_tot,2) - pow(PX_tot,2) - pow(PY_tot,2) - pow(PZ_tot,2) )"))


oc_m_values = df.Take[R.Double_t]("Oc_M")
m_inv_values = df.Take[R.Double_t]("M_inv")

pearson_corr = np.corrcoef(oc_m_values, m_inv_values)[0, 1]
print(f"Pearson-Korrelationskoeffizient (Oc_M vs. M_inv): {pearson_corr:.4f}")

bins  = 60
h2 = df.Histo2D(("h2","Korrelation: #it{m}(#Omega_{c}^{-}) vs. ""#it{m}(#Xi^{-} #pi^{+} K^{-});"
     "#it{m}(#Omega_{c}^{-})  [MeV/#it{c}^{2}];""#it{m}(#Xi^{-} #pi^{+} K^{-})  [MeV/#it{c}^{2}]",
     bins, mass -30, mass +30,bins, 1900, 2700),"Oc_M", "M_inv")

#y achse und titel ändern je nach zerfall 
# 1:    #it{m}(#Xi^{-} #pi^{+} #K^{-} #pi^{+})
# 2:    #it{m}(#Omega^{-} #pi^{+} #pi^{-} #pi^{+})
# 3:    #it{m}(#Xi^{-} K_{s}^{0} #pi^{+})



c2 = R.TCanvas("c2", "Oc_M vs M_inv", 1200, 1000)
c2.SetLeftMargin(0.14)

h2.Draw("COLZ")

# box nach oben links verschieben
R.gPad.Update()
stats = h2.GetListOfFunctions().FindObject("stats")
if stats:
    stats.SetX1NDC(0.15)
    stats.SetX2NDC(0.45)
    stats.SetY1NDC(0.75)
    stats.SetY2NDC(0.88)

c2.SaveAs(f"Run3/Plots_Oc_zerfall{decay}/Oc_M_vs_M_inv_{name}.png")


if decay == "3":
    for tmp in (tmp1, tmp2):
        if os.path.exists(tmp):
            os.remove(tmp)
