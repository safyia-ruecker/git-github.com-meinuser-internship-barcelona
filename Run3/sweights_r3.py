import ROOT as R
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
from apd import AnalysisData
from ROOT import RooStats


R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.WARNING)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

# --- Einstellungen ---
out_dir = "Run3/Plots_Oc_zerfall1"
mass = 2695
mass_min, mass_max = mass - 40, mass + 40

# bdt und features laden
bdt = joblib.load("Simulation/Plots_zerfall1_DDL/best_bdt.model")
features = joblib.load("Simulation/Plots_zerfall1_DDL/selected_features.joblib")

#feautures aus bdt in Run 3 andere namen zuordnen
features_rename = {"Omegac_FDCHI2_OWNPV": "Oc_OWNPVFDCHI2", "pi_Omegac_1_ProbNNk": "pi0_ProbNNk", "pi_Omegac_2_ProbNNk":"pi1_ProbNNk",
    "Omegac_DIRA_OWNPV": "Oc_OWNPVDIRA", "K_PIDK":"K_PID_K", "pi_Omegac_1_PIDK": "pi0_PID_K", "pi_Omegac_2_PIDK": "pi1_PID_K",
    "K_ProbNNk":"K_ProbNNk", "pi_ProbNNpi": "L_pi_ProbNNpi", "Omegac_ENDVERTEX_CHI2":"Oc_VCHI2DOF"}

features_run3 = [features_rename.get(f, f) for f in features]

inverse_rename = {v: k for k, v in features_rename.items()}

datasets = AnalysisData("charm", "hyperons")

root_files_24_up_c3 = datasets(name="hyperons_sprucing24c3_up")
root_files_24_up_c4 = datasets(name="hyperons_sprucing24c4_up")
root_files_24_down_c3 = datasets(name="hyperons_sprucing24c3_down")
root_files_24_down_c4 = datasets(name="hyperons_sprucing24c4_down")
root_files_24_down_2 = datasets(name="hyperons_2024_down_2")

root_files = root_files_24_up_c4 + root_files_24_up_c3 + root_files_24_down_c3 + root_files_24_down_c4
tree_name= f'Hlt2Charm_Oc0ToXimKmPipPip_DDL/t'
df = R.ROOT.RDataFrame(tree_name, root_files)
print('len_files:', len(root_files))

# --- starke Filter ohne BDT ---
df_filtered_0 = df.Filter('abs(Oc_M - 2695) < 50 && Oc_PT > 1500 && K_PT > 400 && pi0_PT > 350 && pi1_PT > 350')\
    .Filter('abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10 && Oc_VCHI2DOF < 9')\
    .Filter('K_OWNPVIPCHI2 > 2.4 && pi1_OWNPVIPCHI2 > 1.9 && pi0_OWNPVIPCHI2 > 1.9 && Oc_OWNPVFDCHI2 > 15')\
    .Filter('Xi_OWNPVFDCHI2 > 30 && pi0_ProbNNpi * (1 - pi0_ProbNNk) > 0.4 && pi1_ProbNNpi * (1 - pi1_ProbNNk) > 0.4')\
    .Filter('K_ProbNNk * (1 - K_ProbNNpi) > 0.25 && Oc_OWNPVDIRA > 0.9999')

#------- Filter mit BDT ------------
df = df.Filter("abs(Oc_M - 2695) < 100 && Oc_PT > 2000")\
       .Filter("K_PT > 400 && pi0_PT > 250 && pi1_PT > 250 && Xi_PT > 1000")\
       .Filter("Oc_VCHI2DOF < 20 && Oc_OWNPVIP < 0.1 && Oc_OWNPVIPCHI2 < 9")\
       .Filter("K_MINIPCHI2 > 1 && pi0_MINIPCHI2 > 1 && pi1_MINIPCHI2 > 1")\
       .Filter("Oc_OWNPVDIRA > 0.9995")\
       .Filter("pi0_ProbNNk < 0.025 && pi1_ProbNNk < 0.025")\
       .Filter("pi0_ProbNNpi > 0.7 && pi1_ProbNNpi > 0.7")\
       .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")\
       .Filter("abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10")

#Filter aus BDT Run2 
# df=df.Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")\
#     .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")\
#     .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")\
#     .Filter("K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1")\
#     .Filter("Omegac_DIRA_OWNPV > 0.9995")\
#     .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025")\
#     .Filter("pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7")\
#     .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")\
#     .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))\


print('Filter abgeschlossen')

variables_minv = ["Xi_PX", "Xi_PY", "Xi_PZ", "Xi_M","K_PX", "K_PY", "K_PZ",
    "pi0_PX", "pi0_PY", "pi0_PZ","pi1_PX", "pi1_PY", "pi1_PZ"]

df_filtered = pd.DataFrame(df_filtered_0.AsNumpy(columns=["Oc_M"] + variables_minv))
df_data = pd.DataFrame(df.AsNumpy(columns=features_run3 + ["Oc_M"] + variables_minv))
print('pd frames erstellt')

#--- M_inv berechnen für Filter ohne BDT-------
Xi_M = 1321.71
K_M = 493.68
pi_M = 139.57


E_Xi = np.sqrt(df_filtered["Xi_PX"]**2 + df_filtered["Xi_PY"]**2 + df_filtered["Xi_PZ"]**2 + df_filtered["Xi_M"]**2)
E_K  = np.sqrt(df_filtered["K_PX"]**2 + df_filtered["K_PY"]**2 + df_filtered["K_PZ"]**2 + K_M**2)
E_pi0 = np.sqrt(df_filtered["pi0_PX"]**2 + df_filtered["pi0_PY"]**2 + df_filtered["pi0_PZ"]**2 + pi_M**2)
E_pi1 = np.sqrt(df_filtered["pi1_PX"]**2 + df_filtered["pi1_PY"]**2 + df_filtered["pi1_PZ"]**2 + pi_M**2)

PX_1 = df_filtered["Xi_PX"] + df_filtered["K_PX"] + df_filtered["pi0_PX"]
PY_1 = df_filtered["Xi_PY"] + df_filtered["K_PY"] + df_filtered["pi0_PY"]
PZ_1 = df_filtered["Xi_PZ"] + df_filtered["K_PZ"] + df_filtered["pi0_PZ"]

PX_2 = df_filtered["Xi_PX"] + df_filtered["K_PX"] + df_filtered["pi1_PX"]
PY_2 = df_filtered["Xi_PY"] + df_filtered["K_PY"] + df_filtered["pi1_PY"]
PZ_2 = df_filtered["Xi_PZ"] + df_filtered["K_PZ"] + df_filtered["pi1_PZ"]

E_tot_1 = E_Xi + E_K + E_pi0
E_tot_2 = E_Xi + E_K + E_pi1

M_inv_1 = np.sqrt(E_tot_1**2 - PX_1**2 - PY_1**2 - PZ_1**2)
M_inv_2 = np.sqrt(E_tot_2**2 - PX_2**2 - PY_2**2 - PZ_2**2)

df_filtered["M_inv_1"] = M_inv_1 - df_filtered["Xi_M"] + Xi_M
df_filtered["M_inv_2"] = M_inv_2 - df_filtered["Xi_M"] + Xi_M
df_filtered["M_inv_g"] = df_filtered[["M_inv_1", "M_inv_2"]].max(axis=1)
df_filtered["M_inv_k"] = df_filtered[["M_inv_1", "M_inv_2"]].min(axis=1)

#fit Oc_M mit filtern ohne bdt
x_mass = R.RooRealVar("Oc_M", "Oc_M", mass_min, mass_max)
roo_vars = R.RooArgSet(x_mass)

fit_mask_filtered = (df_filtered["Oc_M"] > mass_min) & (df_filtered["Oc_M"] < mass_max)
rdf_filtered = R.RDF.FromNumpy({"Oc_M": df_filtered.loc[fit_mask_filtered, "Oc_M"].values})

helper = R.RooDataSetHelper("data", "data", roo_vars)
dataset_helper = rdf_filtered.Book(R.std.move(helper), ["Oc_M"])
RDS_filtered = dataset_helper.GetValue()

mean = R.RooRealVar("mean", "mean", 2695, mass_min, mass_max)
sigma = R.RooRealVar("sigma", "sigma", 5, 0.1, 30)
signal = R.RooGaussian('Gaussian', 'Gaussian', x_mass, mean, sigma)

c1 = R.RooRealVar("c1", "c1", 0, -1, 1)
bkg = R.RooChebychev("bkg", "bkg", x_mass, R.RooArgList(c1))

n_total = RDS_filtered.sumEntries()
nsig = R.RooRealVar("Nsig", "Signal yield", 0.01 * n_total, 0, 1.2 * n_total)
nbkg = R.RooRealVar("Nbkg", "Background yield", 0.99 * n_total, 0, 1.2 * n_total)

model = R.RooAddPdf("model", "model", R.RooArgList(signal, bkg), R.RooArgList(nsig, nbkg))
model.fitTo(RDS_filtered, R.RooFit.Save())

#plot
xframe = x_mass.frame(R.RooFit.Title("Fit Result without BDT"), R.RooFit.Bins(50))

RDS_filtered.plotOn(xframe, R.RooFit.Name("Data"))
model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name("PDF"))
model.plotOn(xframe, R.RooFit.Components("Gaussian"), R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("signal"))
model.plotOn(xframe, R.RooFit.Components("bkg"), R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Background"))

model.paramOn(xframe,R.RooFit.Parameters(R.RooArgSet(mean, sigma, nsig, nbkg)),
    R.RooFit.Format("NEU", R.RooFit.AutoPrecision(2)),R.RooFit.Layout(0.60, 0.92, 0.88),R.RooFit.ShowConstants(True))

xlabel_root = "m(Oc) [MeV/c^{2}]"
xframe.GetXaxis().SetTitle(xlabel_root)
bin_width = (mass_max - mass_min) / 50
xframe.GetYaxis().SetTitle(f"Candidates / ({bin_width:.2f} MeV/#it{{c}}^{{2}})")

c = R.TCanvas("fit_canvas_nobdt", "Fit Result no BDT", 1600, 1000)
c.SetFillColor(R.kYellow)
c.GetPad(0).SetFillColor(0)

xframe.Draw()

legend = R.TLegend(0.20, 0.68, 0.40, 0.86)
legend.SetTextSize(0.04)
legend.AddEntry("Data", "Data", "p")
legend.AddEntry("PDF", "Total Fit", "l")
legend.AddEntry("signal", "Signal (Gauss)", "l")
legend.AddEntry("Background", "Background", "l")
legend.Draw()

fit_variable = "Oc_M"
c.SaveAs(f"{out_dir}/fit_{fit_variable}_nobdt.png")
print("Fit Oc_M für df_filtered abgeschlossen")

# sweights berechnen
sData_filtered = RooStats.SPlot("sData", "sData", RDS_filtered, model, R.RooArgList(nsig, nbkg))
weights_filtered = [RDS_filtered.get(i).getRealValue("Nsig_sw") for i in range(RDS_filtered.numEntries())]

df_filtered["w_sig"] = 0.0
df_filtered.iloc[:len(weights_filtered), df_filtered.columns.get_loc("w_sig")] = weights_filtered


for particle in ["M_inv_g", "M_inv_k"]:
    data = df_filtered[particle]
    w = df_filtered["w_sig"]
    bins = np.linspace(1930, 2570, 70)

    plt.figure()
    plt.hist(data, bins=bins, weights=w, color='green', histtype='step')
    plt.xlabel(r'$m(\Xi^{-}\pi^{+}K^{-}) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]')
    plt.ylabel('sWeighted Yield')
    plt.title(f'{particle} (sweighted, filtered without BDT)')
    if particle == "M_inv_g":
        for x in [2470, 2380, 2250]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    else:
        for x in [2250, 2380, 2470]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{particle}_nobdt_sweighted_70b_filtered.png')
    plt.close()

    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    hist, _ = np.histogram(data, bins=bins, weights=w)
    hist_sq, _ = np.histogram(data, bins=bins, weights=w**2)
    errors = np.sqrt(hist_sq)

    plt.figure()
    plt.errorbar(bin_centers, hist, yerr=errors, fmt='o', capsize=2)
    plt.xlabel(r'$m(\Xi^{-}\pi^{+}K^{-}) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]')
    plt.ylabel('sWeighted Yield')
    plt.title(f'{particle} (sweighted, filtered without BDT)')
    plt.xlim((1930, 2570))
    if particle == "M_inv_g":
        for x in [2470, 2380, 2250]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    else:
        for x in [2250, 2380, 2470]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{particle}_nobdt_sweighted_errorbar_70b_filtered.png')
    plt.close()


#----------- BDT ------------------------------------
cut_values = [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]


for cut in cut_values:
    df_cut = df_data.copy()

    # bdt werte als spalte hinzufügen (dafür muss ich wieder featurenamen aus run 2 umbenennen) und cut
    df_bdt_input = df_cut.rename(columns=inverse_rename)
    df_cut["BDT"] = bdt.predict_proba(df_bdt_input[features])[:, 1]
    df_cut = df_cut[df_cut["BDT"] > cut]
    print('BDT cut durchgeführt')

    # --- M_inv berechnen --- #hier alle spaltennamen ändern 
    E_Xi = np.sqrt(df_cut["Xi_PX"]**2 + df_cut["Xi_PY"]**2 + df_cut["Xi_PZ"]**2 + df_cut["Xi_M"]**2)
    E_K  = np.sqrt(df_cut["K_PX"]**2 + df_cut["K_PY"]**2 + df_cut["K_PZ"]**2 + K_M**2)
    E_pi1 = np.sqrt(df_cut["pi0_PX"]**2 + df_cut["pi0_PY"]**2 + df_cut["pi0_PZ"]**2 + pi_M**2)
    E_pi2 = np.sqrt(df_cut["pi1_PX"]**2 + df_cut["pi1_PY"]**2 + df_cut["pi1_PZ"]**2 + pi_M**2)

    PX_1 = df_cut["Xi_PX"] + df_cut["K_PX"] + df_cut["pi0_PX"]
    PY_1 = df_cut["Xi_PY"] + df_cut["K_PY"] + df_cut["pi0_PY"]
    PZ_1 = df_cut["Xi_PZ"] + df_cut["K_PZ"] + df_cut["pi0_PZ"]
    PX_2 = df_cut["Xi_PX"] + df_cut["K_PX"] + df_cut["pi1_PX"]
    PY_2 = df_cut["Xi_PY"] + df_cut["K_PY"] + df_cut["pi1_PY"]
    PZ_2 = df_cut["Xi_PZ"] + df_cut["K_PZ"] + df_cut["pi1_PZ"]

    E_tot_1 = E_Xi + E_K + E_pi1
    E_tot_2 = E_Xi + E_K + E_pi2

    M_inv_1 = np.sqrt(E_tot_1**2 - PX_1**2 - PY_1**2 - PZ_1**2)
    M_inv_2 = np.sqrt(E_tot_2**2 - PX_2**2 - PY_2**2 - PZ_2**2)

    df_cut["M_inv_1"] = M_inv_1 - df_cut["Xi_M"] + Xi_M
    df_cut["M_inv_2"] = M_inv_2 - df_cut["Xi_M"] + Xi_M

    df_cut["M_inv_g"] = df_cut[["M_inv_1", "M_inv_2"]].max(axis=1)
    df_cut["M_inv_k"] = df_cut[["M_inv_1", "M_inv_2"]].min(axis=1)

    #------ fit Oc_M mit gewähltem bdt cut ----------
    fit_mask = (df_cut["Oc_M"] > mass_min) & (df_cut["Oc_M"] < mass_max) #fit nur in dem bereich 
    rdf = R.RDF.FromNumpy({"Oc_M": df_cut.loc[fit_mask, "Oc_M"].values})

    helper = R.RooDataSetHelper("data", "data", roo_vars)
    dataset_helper = rdf.Book(R.std.move(helper), ["Oc_M"])
    RDS = dataset_helper.GetValue()

    mean = R.RooRealVar("mean", "mean", 2695, mass_min, mass_max)
    sigma = R.RooRealVar("sigma", "sigma", 5, 0.1, 30)
    signal = R.RooGaussian('Gaussian', 'Gaussian', x_mass, mean, sigma)

    c1 = R.RooRealVar("c1", "c1", 0, -1, 1)
    bkg = R.RooChebychev("bkg", "bkg", x_mass, R.RooArgList(c1))

    n_total = RDS.sumEntries()
    nsig = R.RooRealVar("Nsig", "Signal yield", 0.01 * n_total, 0, 1.2 * n_total)
    nbkg = R.RooRealVar("Nbkg", "Background yield", 0.99 * n_total, 0, 1.2 * n_total)

    model = R.RooAddPdf("model", "model", R.RooArgList(signal, bkg), R.RooArgList(nsig, nbkg))
    model.fitTo(RDS, R.RooFit.Save())

    print('Fit Omegac_M durchgeführt')

    #s weights ermitteln
    sData = RooStats.SPlot("sData", "sData", RDS, model, R.RooArgList(nsig, nbkg)) #fügt gewichte sweight als neue spalte in den RDS_data hinzu:"N_{sig}_sw" 
    weights = []
    bkg_weights = []
    weight_sum = []

    for i in range(RDS.numEntries()):
        obs = RDS.get(i)
        sig_w = obs.getRealValue("Nsig_sw")
        bkg_w = obs.getRealValue("Nbkg_sw")
        weights.append(sig_w)
        bkg_weights.append(bkg_w)
        weight_sum.append(sig_w + bkg_w)

    df_cut["w_sig"] = 0.0
    df_cut.loc[fit_mask, "w_sig"] = pd.Series(weights, index=df_cut[fit_mask].index)

    #hist der summe der weights (solte um 1 liegen)
    # plt.figure()
    # plt.hist(weight_sum, bins=50, histtype='step')
    # plt.xlabel("w_sig  +  w_bkg")
    # plt.ylabel("Ereignisse")
    # plt.title("Verteilung der Summe der sWeights")
    # plt.tight_layout()
    # plt.savefig(f'{out_dir}/wSum_{int(cut*100)}.png')
    # plt.close()

    #events mit gültigem sweight
    valid = df_cut["w_sig"].notna()

    for particle in ["M_inv_g", "M_inv_k"]:
        data = df_cut.loc[valid, particle]
        w = df_cut.loc[valid, "w_sig"]
        bins = np.linspace(1930, 2570, 70)

        plt.figure()
        plt.hist(data, bins=bins, weights=w, color='green', histtype='step')
        plt.xlabel(rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]')
        plt.ylabel('sWeighted Yield')
        plt.title(f'{particle} (sweighted, BDT > {cut})')
        if particle == "M_inv_g":
            for x in [2470, 2380, 2250]:
                plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
        elif particle == "M_inv_k":
            for x in [2250, 2380, 2470]:
                plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
        plt.tight_layout()
        plt.savefig(f'{out_dir}/{particle}_sweighted_70b_{int(cut*100)}.png')
        plt.close()

        #errorbar
        bin_centers = 0.5 * (bins[1:] + bins[:-1])
        hist, _ = np.histogram(data, bins=bins, weights=w)
        hist_sq, _ = np.histogram(data, bins=bins, weights=w**2)
        errors = np.sqrt(hist_sq)

        plt.figure()
        plt.errorbar(bin_centers, hist, yerr=errors, fmt='o', capsize=2)
        plt.xlabel(rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]')
        plt.ylabel('sWeighted Yield')
        plt.title(f'{particle} (sweighted, BDT > {cut})')
        plt.xlim((1930, 2570))
        if particle == "M_inv_g":
            for x in [2470, 2380, 2250]:
                plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
        elif particle == "M_inv_k":
            for x in [2250, 2380, 2470]:
                plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
        plt.tight_layout()
        plt.savefig(f'{out_dir}/{particle}_sweighted_errorbar_70b_{int(cut*100)}.png')
        plt.close()
