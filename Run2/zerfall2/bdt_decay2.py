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

import joblib
model_path = f"Simulation/Plots_zerfall1_DDL"
bdt = joblib.load(f"{model_path}/best_bdt.model")
features = joblib.load(f"{model_path}/selected_features.joblib")

track = "DDL"

# daten direkt aus apd einlesen
datasets = AnalysisData("charm", "hyperon_spectroscopy")
variablen = ['Omegac_M']

root_files_17_d = datasets(name="data_omegapipipi_17_magdown_job")
root_files_18_d = datasets(name="data_omegapipipi_18_magdown_job")
root_files_16_d = datasets(name="data_omegapipipi_16_magdown_job")
root_files_17_u = datasets(name="data_omegapipipi_17_magup_job")
root_files_18_u = datasets(name="data_omegapipipi_18_magup_job")
root_files_16_u = datasets(name="data_omegapipipi_16_magup_job")


if track == "DDD":
    root_files = root_files_17_d+root_files_18_d+root_files_17_u+root_files_18_u

if track == "DDL":
    root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u


print('len_files (gesamt):', len(root_files))

#da BDT nur auf DDL trainiert wende diesen auch zunächst nur auf DDL Daten von decay 2 an
tree_name = f'TupleOmegac2OmegaPiPiPi_{track}/DecayTree'

# für Zerfall 2 die Filter von Zerfall 1 mit pi_mi ergänzt und Xi durch Omega ersetzt (mit teilwesie anderen werten filter)
# außerdem nimmt pi_mi die Rolle von K aus Zerfall 1 ein (Umbenennung in Filtern)

#hier filter analog zu zerfall 1
df = (R.ROOT.RDataFrame(tree_name, root_files)\
    .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 1000")
    .Filter("pi_mi_Omegac_PT > 200 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Omega_PT > 1000") 
    .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
    .Filter("pi_mi_Omegac_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1")
    .Filter("Omegac_DIRA_OWNPV > 0.9995")
    .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025 && pi_mi_Omegac_ProbNNk < 0.025")
    .Filter("pi_Omegac_1_ProbNNpi > 0.6 && pi_Omegac_2_ProbNNpi > 0.6 && pi_mi_Omegac_ProbNNpi > 0.6")
    .Filter("pi_mi_Omegac_ProbNNpi > 0.6 && pi_mi_Omegac_ProbNNk < 0.3")
    .Filter("abs(Omega_M - 1672) < 15 && abs(L0_M - 1115) < 10"))


print('Filter abgeschlossen')

df_pd = pd.DataFrame(df.AsNumpy(columns=features + ["Omegac_M", "pi_mi_Omegac_ProbNNpi","pi_mi_Omegac_PIDp"])) #für mapping

print("pd frame Simulation erstellt")

# Umbenennung einige features BDT passend zu Zerfall 2 
df_map = df_pd.copy()

# d1:K d2:pi_mi_Omegac 
df_map["K_ProbNNk"] = df_map["pi_mi_Omegac_ProbNNpi"]

# idee: K_PIDK = - pi_mi_Omegac_PIDp (da ungefähr gilt: -PIDp = PIDpi)
df_map["K_PIDK"] = -df_map["pi_mi_Omegac_PIDp"]

#--- BDT anwenden ---
df_pd["BDT"] = bdt.predict_proba(df_map[features])[:, 1]

df_pd["BDT"] = bdt.predict_proba(df_pd[features])[:, 1]
print('BDT Spalte angehangen')


#einstellungen
mass = 2695
mass_min, mass_max = mass - 40, mass + 40
cut_values = [0.80, 0.85, 0.90, 0.95]

x_range = R.RooRealVar("Omegac_M", "Omegac_M", mass_min, mass_max)
roo_vars = R.RooArgSet(x_range)

def fit(df_input, label, title_suffix):

    fit_mask = (df_input["Omegac_M"] > mass_min) & (df_input["Omegac_M"] < mass_max)

    # RooDataSet
    data_for_rds = {"Omegac_M": df_input.loc[fit_mask, "Omegac_M"].values}
    rdf = R.RDF.FromNumpy(data_for_rds)
    helper = R.RooDataSetHelper(f"data_{label}", f"data_{label}", roo_vars)
    dataset_helper = rdf.Book(R.std.move(helper), list(data_for_rds.keys()))
    RDS = dataset_helper.GetValue()

    mean   = R.RooRealVar(f"mean", "mean", mass, mass - 25, mass + 25)
    sigma  = R.RooRealVar(f"sigma", "sigma", 5, 0.1, 30)
    gauss  = R.RooGaussian(f"Gaussian_{label}", "Gaussian", x_range, mean, sigma)

    c1     = R.RooRealVar(f"c1_{label}", "Constant term", 0, -1, +1)
    cheb   = R.RooChebychev(f"bkg_model_{label}", "Background Model", x_range, R.RooArgList(c1))

    entries_data = RDS.sumEntries()
    nsig  = R.RooRealVar(f"Nsig", "Signal yield", entries_data * 0.2, 0, 1.2 * entries_data)
    nbkg  = R.RooRealVar(f"Nbkg", "Background yield", entries_data * 0.8, 0, 1.2 * entries_data)
    model = R.RooAddPdf(f"model_{label}", "model", R.RooArgList(gauss, cheb), R.RooArgList(nsig, nbkg))

    results = model.fitTo(RDS, R.RooFit.Save(True))
    results.Print()

    xframe = x_range.frame(R.RooFit.Title(f"Fit Result {track} | {title_suffix}"), R.RooFit.Bins(50))

    # Daten + PDF + Komponenten plotten
    RDS.plotOn(xframe, R.RooFit.Name(f"Data_{label}"))
    model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name(f"PDF_{label}"))
    model.plotOn(xframe, R.RooFit.Components(gauss.GetName()),
                 R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name(f"Signal_{label}"))
    model.plotOn(xframe, R.RooFit.Components(cheb.GetName()),
                 R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name(f"Background_{label}"))

    # Parameter-Box 
    pars_to_show = R.RooArgSet(mean, sigma, nsig, nbkg)
    model.paramOn(xframe,R.RooFit.Parameters(pars_to_show),R.RooFit.Format("NEU", R.RooFit.AutoPrecision(2)),
        R.RooFit.Layout(0.60, 0.88, 0.88))

    xframe.GetXaxis().SetTitle("#it{m}(#Omega_{c}^{-}) [MeV/#it{c}^{2}]")
    bin_width = (x_range.getMax() - x_range.getMin()) / 50
    xframe.GetYaxis().SetTitle(f"Candidates/({bin_width:.2f} MeV/#it{{c}}^{{2}})")

    c = R.TCanvas(f"fit_canvas_{label}", "Fit Results", 1600, 1000)
    xframe.Draw()

    leg = R.TLegend(0.2, 0.68, 0.40, 0.86)
    leg.SetTextSize(0.04)
    leg.AddEntry(xframe.findObject(f"Data_{label}"), "Data", "p")
    leg.AddEntry(xframe.findObject(f"PDF_{label}"), "Total Fit", "l")
    leg.AddEntry(xframe.findObject(f"Signal_{label}"), "Signal Fit", "l")
    leg.AddEntry(xframe.findObject(f"Background_{label}"), "Background Fit", "l")
    leg.Draw()

    c.Update()
    c.SaveAs(f"Run2/zerfall2/fit_{label}_Omegac_{track}.png")




# --- Fit ohne BDT-Cut 
fit(df_pd, "ohne_bdt", "nur Filter (kein BDT)")

# --- Fits mit BDT-Cuts ---
for cut in cut_values:
    df_cut = df_pd[df_pd["BDT"] > cut].copy()
    fit(df_cut, f"mit_bdt_{int(cut*100)}", f"BDT > {cut:.2f}")
