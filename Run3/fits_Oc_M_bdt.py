
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import argparse
import ROOT as R
from apd import AnalysisData
from sklearn.metrics import auc, roc_curve


R.EnableImplicitMT()
R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.WARNING)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

# --- Einstellungen ---
out_dir = "Run3/Plots_Oc_zerfall1"
import os
os.makedirs(out_dir, exist_ok=True)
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
#print(df.GetColumnNames())


df = df.Filter("abs(Oc_M - 2695) < 100 && Oc_PT > 2000")\
       .Filter("K_PT > 400 && pi0_PT > 250 && pi1_PT > 250 && Xi_PT > 1000")\
       .Filter("Oc_VCHI2DOF < 20 && Oc_OWNPVIP < 0.1 && Oc_OWNPVIPCHI2 < 9")\
       .Filter("K_MINIPCHI2 > 1 && pi0_MINIPCHI2 > 1 && pi1_MINIPCHI2 > 1")\
       .Filter("Oc_OWNPVDIRA > 0.9995")\
       .Filter("pi0_ProbNNk < 0.025 && pi1_ProbNNk < 0.025")\
       .Filter("pi0_ProbNNpi > 0.7 && pi1_ProbNNpi > 0.7")\
       .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")\
       .Filter("abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10")

print("Filter abgeschlossen")

# Run 2
# .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")
# .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")
# .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
# .Filter("K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1") #diese zeile nicht übertragbar
# .Filter("Omegac_DIRA_OWNPV > 0.9995")
# .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025")
# .Filter("pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7")
# .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")
# .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))

list_res = ["Xi_PX", "Xi_PY", "Xi_PZ", "Xi_M", "K_PX", "K_PY", "K_PZ", "pi0_PX", "pi0_PY", "pi0_PZ","pi1_PX", "pi1_PY", "pi1_PZ"]

df_data = pd.DataFrame(df.AsNumpy(columns=features_run3 + ["Oc_M"] + list_res))
print("panda frame erstellt")

# BDT Spalten anhängen vor Resonanzmaske (damit Daten nicht anders gefiltert für BDT)
inverse_rename = {v: k for k, v in features_rename.items()}
df_bdt_input = df_data.rename(columns=inverse_rename)
df_data["BDT"] = bdt.predict_proba(df_bdt_input[features])[:, 1]

#-------- optional Daten nur aus Xi0(1530) und K*(892) Zwischenresonanzen nehmen um bkg zu entfernen ----

Xi_M = 1321.71   
K_M  = 493.677  
pi_M = 139.57039

E_Xi  = np.sqrt(df_data["Xi_PX"]**2  + df_data["Xi_PY"]**2  + df_data["Xi_PZ"]**2  + df_data["Xi_M"]**2)
E_K   = np.sqrt(df_data["K_PX"]**2   + df_data["K_PY"]**2   + df_data["K_PZ"]**2   + K_M**2)
E_pi0 = np.sqrt(df_data["pi0_PX"]**2 + df_data["pi0_PY"]**2 + df_data["pi0_PZ"]**2 + pi_M**2)
E_pi1 = np.sqrt(df_data["pi1_PX"]**2 + df_data["pi1_PY"]**2 + df_data["pi1_PZ"]**2 + pi_M**2)

# --- Invariante Masse Xi + pi ---
PX_XiPi0 = df_data["Xi_PX"] + df_data["pi0_PX"]
PY_XiPi0 = df_data["Xi_PY"] + df_data["pi0_PY"]
PZ_XiPi0 = df_data["Xi_PZ"] + df_data["pi0_PZ"]

PX_XiPi1 = df_data["Xi_PX"] + df_data["pi1_PX"]
PY_XiPi1 = df_data["Xi_PY"] + df_data["pi1_PY"]
PZ_XiPi1 = df_data["Xi_PZ"] + df_data["pi1_PZ"]

E_XiPi0 = E_Xi + E_pi0
E_XiPi1 = E_Xi + E_pi1

M_XiPi0 = np.sqrt(E_XiPi0**2 - PX_XiPi0**2 - PY_XiPi0**2 - PZ_XiPi0**2)
M_XiPi1 = np.sqrt(E_XiPi1**2 - PX_XiPi1**2 - PY_XiPi1**2 - PZ_XiPi1**2)

df_data["M_XiPi0"] = M_XiPi0 - df_data["Xi_M"] + Xi_M
df_data["M_XiPi1"] = M_XiPi1 - df_data["Xi_M"] + Xi_M

# --- Invariante Masse K + pi ---
PX_KPi0 = df_data["K_PX"] + df_data["pi0_PX"]
PY_KPi0 = df_data["K_PY"] + df_data["pi0_PY"]
PZ_KPi0 = df_data["K_PZ"] + df_data["pi0_PZ"]

PX_KPi1 = df_data["K_PX"] + df_data["pi1_PX"]
PY_KPi1 = df_data["K_PY"] + df_data["pi1_PY"]
PZ_KPi1 = df_data["K_PZ"] + df_data["pi1_PZ"]

E_KPi0 = E_K + E_pi0
E_KPi1 = E_K + E_pi1

M_KPi0 = np.sqrt(E_KPi0**2 - PX_KPi0**2 - PY_KPi0**2 - PZ_KPi0**2)
M_KPi1 = np.sqrt(E_KPi1**2 - PX_KPi1**2 - PY_KPi1**2 - PZ_KPi1**2)

df_data["M_KPi0"] = M_KPi0
df_data["M_KPi1"] = M_KPi1

print("Spalten Resonaznen Xi und K angehangen")
# Resonanzintervall
Xi_resonanz = 1530
Kstar_resonanz  = 892

#nur daten nehmen wo eine der beiden Resonanzen auftritt (für Pi0 oder Pi1)
mask_res = (((abs(df_data["M_XiPi0"] - Xi_resonanz) < 20) | (abs(df_data["M_XiPi1"] - Xi_resonanz) < 20)) | ((abs(df_data["M_KPi0"] - Kstar_resonanz)  < 20) | (abs(df_data["M_KPi1"] - Kstar_resonanz)  < 20)))
df_data = df_data[mask_res]
print('Maske benutzt')

#------------------------------------------------------------------------------

#--------- Unterscheidung Omegac_M und M_inv -----------

fit_variable = "Oc_M"

# Achsentitel
xlabel_root = {"Oc_M": "#it{m}(#Omega_{c}^{0}) [MeV/#it{c}^{2}]","M_inv": "m(#Xi^{-} #pi^{+} K^{-}) - m(#Xi^{-}) + 1321.71 [MeV/#it{c}^{2}]"}[fit_variable]

xlabel_matplotlib = {"Oc_M": r"$m(\Omega_c^0)$ [MeV/$c^2$]","M_inv": r"$m(\Xi^{-}\,\pi^{+}K^{-}) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]"}[fit_variable]

# fit-Bereich
mass = 2695
mass_ranges = {"Oc_M": (mass-40, mass+40),"M_inv": (2000, 2600)}
mass_min, mass_max = mass_ranges[fit_variable]

x_mass = R.RooRealVar(fit_variable, fit_variable, mass_min, mass_max)
rooargset = R.RooArgSet(x_mass)
#---------------------------------------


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

def hists(df, particle, unit, cut, out_dir, name2):
    data_all = df[particle]
    n_all = len(data_all)
    print('Anzahl Datenpunkte vor BDT cut:',n_all)

    data_cut = df[df["BDT"] > cut][particle]
    n_cut = len(data_cut)
    print('Anzahl Datenpunkte nach BDT cut:',n_cut)

    _, (l_all, r_all) = interval(data_all, 0.95)
    _, (l_cut, r_cut) = interval(data_cut, 0.95)

    bins_all = np.linspace(l_all, r_all, 50)
    bins_cut = np.linspace(l_cut, r_cut, 50)

    # ohne BDT cut
    plt.figure()
    plt.hist(data_all, bins=bins_all, histtype="step", color="black")
    plt.xlabel(f"{particle} {unit}")
    plt.ylabel("Häufigkeit")
    plt.title(f"{particle} ohne BDT-Cut")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{fit_variable}_no_bdtcut_all_data.png")
    plt.close()

    # mit BDT cut
    plt.figure()
    plt.hist(data_cut, bins=bins_cut, histtype="step", color="blue")
    plt.xlabel(xlabel_matplotlib)
    plt.ylabel("Häufigkeit")
    plt.title(f"{particle} mit BDT > {cut}")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{fit_variable}_cut_{name2}_all_data.png")
    plt.close()

# verschiedene cuts 
for cut, name in zip([0.98, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50], ["98", "95","90", "80", "70", "60", "50"]):
    hists(df_data, "Oc_M", "[MeV/$c^2$]", cut, out_dir, name)

print("hists ausgeführt")

#----------------- fits verschiedener bdt cuts ---------------------------------------

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.WARNING)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

bdt_cuts = [0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79,
     0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89,
     0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]

fom_vals = []
fom_errs = [] 


for cut in bdt_cuts:
    print(f" Fit für BDT-Cut {cut:.2f}")
    df_cut = df_data[df_data["BDT"] > cut]
    print(f"Events nach Cut: {len(df_cut)}")

    rdf_cut = R.RDF.FromNumpy({fit_variable: df_cut[fit_variable].values})
    helper = R.RooDataSetHelper("data", "data", rooargset)
    dataset_helper = rdf_cut.Book(R.std.move(helper), [x_mass.GetName()])
    RDS_data = dataset_helper.GetValue()

    # #ggf auch CB probieren 
    # mean = R.RooRealVar("mean", "mean", 2695, mass_min, mass_max)
    # sigma = R.RooRealVar("sigma", "sigma", 5, 0.1, 30)
    # a_L = R.RooRealVar("a_L", "a_L", 1, 0.1, 20)
    # n_L = R.RooRealVar("n_L", "n_L", 1, 0.1, 20)
    # a_R = R.RooRealVar("a_R", "a_R", 1, 0.1, 20)
    # n_R = R.RooRealVar("n_R", "n_R", 1, 0.1, 20)

    # cb_model = R.RooCrystalBall("cb_model", "cb_model", x_mass, mean, sigma, a_L, n_L, a_R, n_R)

    mean = R.RooRealVar("mean", "mean", mass, mass - 25, mass + 25)
    sigma = R.RooRealVar("sigma", "sigma", 5, 0.1, 30)
    Gaussian = R.RooGaussian('Gaussian', 'Gaussian', x_mass, mean, sigma)

    c1 = R.RooRealVar("c1", "Constant term", 0, -1, +1)
    bkg_model = R.RooChebychev("bkg", "Background", x_mass, R.RooArgList(c1))

    n_total = RDS_data.sumEntries()

    nsig = R.RooRealVar("Nsig", "Signal yield", 0.01 * n_total, 0, 1.2 * n_total)
    nbkg = R.RooRealVar("Nbkg", "Background yield", 0.99 * n_total, 0, 1.2 * n_total)

    #model = R.RooAddPdf("model", "model", R.RooArgList(cb_model, bkg_model), R.RooArgList(nsig, nbkg))
    model = R.RooAddPdf("model", "model", R.RooArgList(Gaussian, bkg_model), R.RooArgList(nsig, nbkg))
    fit_result = model.fitTo(RDS_data, R.RooFit.Save(True))

    nsig_val = nsig.getVal()
    nbkg_val = nbkg.getVal()
    fom = nsig_val / np.sqrt(nsig_val + nbkg_val)
    nsig_err = nsig.getError()
    nbkg_err = nbkg.getError()
    denom = (nsig_val + nbkg_val)**1.5
    fom_err = np.sqrt((nbkg_val / denom * nsig_err)**2 +(0.5 * nsig_val / denom * nbkg_err)**2)
    fom_vals.append(fom)
    fom_errs.append(fom_err)
    print(f" N_sig: {nsig_val:.1f}, N_bkg: {nbkg_val:.1f}, FOM: {fom:.2f} ± {fom_err:.2f}")

    xframe = x_mass.frame(R.RooFit.Title(f"Fit Result for BDT > {cut:.2f}"), R.RooFit.Bins(50))
    RDS_data.plotOn(xframe, R.RooFit.Name("Data"))
    model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name("PDF"))
    model.plotOn(xframe, R.RooFit.Components("Gaussian"), R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed)) #ggf CB
    model.plotOn(xframe, R.RooFit.Components("bkg"), R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed))
    model.paramOn(xframe,R.RooFit.Parameters(R.RooArgSet(mean, sigma, nsig, nbkg)),
    R.RooFit.Format("NEU", R.RooFit.AutoPrecision(2)),R.RooFit.Layout(0.60, 0.92, 0.88),R.RooFit.ShowConstants(True))

    xframe.GetXaxis().SetTitle(xlabel_root)
    bin_width = (mass_max - mass_min) / 50
    xframe.GetYaxis().SetTitle(f"Candidates / ({bin_width:.2f} MeV/#it{{c}}^{{2}})")

    c = R.TCanvas(f"fit_canvas_{int(cut*100)}", f"Fit Result BDT > {cut:.2f}", 1600, 1000)
    xframe.Draw()

    legend = R.TLegend(0.20, 0.68, 0.40, 0.86)
    legend.SetTextSize(0.04)
    legend.AddEntry("Data", "Data", "p")
    legend.AddEntry("PDF", "Total Fit", "l")
    legend.AddEntry("Gaussian", "Signal (Gauss)", "l")
    #legend.AddEntry("cb_model", "Signal (CB)", "l")
    legend.AddEntry("Background", "Background", "l")
    legend.Draw()

    #ggf anderen Plotnamen wenn nicht resonanz data
    #c.SaveAs(f"{out_dir}/fit_{fit_variable}_bdtcut_{int(cut*100):02d}.png")
    c.SaveAs(f"{out_dir}/fit_{fit_variable}_res_data_bdtcut_{int(cut*100):02d}.png")
    

# --- fom-plot ---

plt.figure()
plt.errorbar(bdt_cuts, fom_vals, yerr=fom_errs, fmt='o', label='FOM mit Fehler')
plt.xlabel("BDT-Cut")
plt.ylabel("FOM = S / sqrt(S + B)")
plt.title("FOM vs. BDT-Cut")
plt.grid(True)

# besten Cut markieren
best_idx = np.argmax(fom_vals)
best_cut = bdt_cuts[best_idx]
best_fom = fom_vals[best_idx]
plt.axvline(best_cut, color='green', linestyle='--', label=f"Best Cut = {best_cut:.2f}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{out_dir}/fom_res_data_vs_bdtcut_{fit_variable}.png")
plt.close()

print(f"Optimaler Cut: {best_cut:.2f} mit FOM = {best_fom:.2f}")


#----- smoothere funktion fom plot ------
from scipy.interpolate import UnivariateSpline


spline = UnivariateSpline(bdt_cuts, fom_vals, k=4, s=5)

bdt_fine = np.linspace(min(bdt_cuts), max(bdt_cuts), 1000)
fom_smooth = spline(bdt_fine)

#max
max_idx = np.argmax(fom_smooth)
best_cut_spline = bdt_fine[max_idx]
best_fom_spline = fom_smooth[max_idx]

#plot
plt.figure()
plt.errorbar(bdt_cuts, fom_vals, yerr=fom_errs, fmt='o', label='FOM (data)')
plt.plot(bdt_fine, fom_smooth, '-', linewidth=1, label='Spline')

plt.axvline(best_cut_spline, color='green', linestyle='--', label=f"Best (spline): {best_cut_spline:.3f}")
plt.xlabel("BDT-Cut")
plt.ylabel("FOM = S / sqrt(S + B)")
plt.title("FOM vs. BDT-Cut (Spline)")
plt.grid(True)

plt.legend()
plt.tight_layout()
plt.savefig(f"{out_dir}/fom_res_data_vs_bdtcut_spline_5_{fit_variable}.png")
plt.close()

print(f"Optimaler (Spline) Cut: {best_cut_spline:.2f} mit FOM = {best_fom_spline:.2f}")
