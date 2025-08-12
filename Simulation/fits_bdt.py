
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import argparse
import ROOT as R
from apd import AnalysisData
from sklearn.metrics import auc, roc_curve


out_dir = f"Simulation/Plots_zerfall1_mix"

# lade gespeicherten bdt und selected features
bdt = joblib.load(f"Simulation/Plots_zerfall1_DDL/best_bdt.model")
features = joblib.load(f"Simulation/Plots_zerfall1_DDL/selected_features.joblib")

print("Selektierte features von BDT:", features)
print("Optimierte Parameter:", bdt.get_params())

datasets = AnalysisData("charm", "hyperon_spectroscopy")

root_files_17_d = datasets(name="data_xipikpi_17_magdown_job")
root_files_18_d = datasets(name="data_xipikpi_18_magdown_job")
root_files_16_d = datasets(name="data_xipikpi_16_magdown_job")
root_files_17_u = datasets(name="data_xipikpi_17_magup_job")
root_files_18_u = datasets(name="data_xipikpi_18_magup_job")
root_files_16_u = datasets(name="data_xipikpi_16_magup_job")
root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

print('len_files (gesamt):', len(root_files))
tree_name1= f"TupleOmegac2XiPiKPi_DDL/DecayTree"
tree_name2= f"TupleOmegac2XiPiKPi_DDD/DecayTree"

sim_files = ["/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagUp.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagUp.root"]

#Filter auf alle Rootframes
def get_filtered_dataframe(tree_name, files, is_simulation=False):
    df = R.RDataFrame(tree_name, files)
    df_filtered = (df
        .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")
        .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")
        .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
        .Filter("K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1")
        .Filter("Omegac_DIRA_OWNPV > 0.9995")
        .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025")
        .Filter("pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7")
        .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")
        .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))

    if is_simulation:
        df_filtered = df_filtered.Filter("Omegac_BKGCAT==20")
    return df_filtered

df1 = get_filtered_dataframe(tree_name1, sim_files, is_simulation=True)
df2 = get_filtered_dataframe(tree_name2, sim_files, is_simulation=True)

df3 = get_filtered_dataframe(tree_name1, root_files, is_simulation=False)
df4 = get_filtered_dataframe(tree_name2, root_files, is_simulation=False)

#DDL und DDD zusammenführen 
df1_np = pd.DataFrame(df1.AsNumpy(columns=features + ["Omegac_M"]))
df2_np = pd.DataFrame(df2.AsNumpy(columns=features + ["Omegac_M"]))
df3_np = pd.DataFrame(df3.AsNumpy(columns=features + ["Omegac_M"]))
df4_np = pd.DataFrame(df4.AsNumpy(columns=features + ["Omegac_M"]))

df_sim = pd.concat([df1_np, df2_np], ignore_index=True)
df_data = pd.concat([df3_np, df4_np], ignore_index=True)
print("DDL und DDD zusammengeführt in pandasframes")

# bdt werte als spalte hinzufügen 
df_sim["BDT"] = bdt.predict_proba(df_sim[features])[:, 1]
df_data["BDT"] = bdt.predict_proba(df_data[features])[:, 1]

#--------- Unterscheidung Omegac_M und M_inv -----------

fit_variable = "Omegac_M"  # hier ggf zu "M_inv" ändern

# Achsentitel
xlabel_root = {"Omegac_M": "#it{m}(#Omega_{c}^{0}) [MeV/#it{c}^{2}]","M_inv": "m(#Xi^{-} #pi^{+} K^{-}) - m(#Xi^{-}) + 1321.71 [MeV/#it{c}^{2}]"}[fit_variable]

xlabel_matplotlib = {"Omegac_M": r"$m(\Omega_c^0)$ [MeV/$c^2$]","M_inv": r"$m(\Xi^{-}\,\pi^{+}K^{-}) - m(\Xi^{-}) + 1321.71$ [MeV/$c^2$]"}[fit_variable]

# fit-Bereich
mass = 2695
mass_ranges = {"Omegac_M": (mass-40, mass+40),"M_inv": (2000, 2600)}
mass_min, mass_max = mass_ranges[fit_variable]

x_mass = R.RooRealVar(fit_variable, fit_variable, mass_min, mass_max)
rooargset = R.RooArgSet(x_mass)
#---------------------------------------

def bdt_performance(model, df, features):
    y_true = df["category"]
    y_score = model.predict_proba(df[features])[:, 1]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_score = auc(fpr, tpr)
    return auc_score, fpr, tpr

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
    hists(df_data, "Omegac_M", "[MeV/$c^2$]", cut, out_dir, name)

print("hists ausgeführt")
hists(df_data, "Omegac_M", "[MeV/$c^2$]", 0.7, out_dir, "70")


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

    df_sim_selected = df_sim[df_sim["BDT"] > cut]
    rdf_sim = R.RDF.FromNumpy({fit_variable: df_sim_selected[fit_variable].values})
    helper_sim = R.RooDataSetHelper("sim_data", "sim_data", rooargset)
    RDS_sim = rdf_sim.Book(R.std.move(helper_sim), [x_mass.GetName()]).GetValue()

    #CB fit Simulation für Ermittlung sigma,...
    mean_sim = R.RooRealVar("mean_sim", "mean_sim", 2695, mass_min, mass_max)
    sigma_sim = R.RooRealVar("sigma_sim", "sigma_sim", 5, 1, 30)
    a_L_sim = R.RooRealVar("a_L_sim", "a_L_sim", 1, 0.1, 20)
    n_L_sim = R.RooRealVar("n_L_sim", "n_L_sim", 1, 0.1, 20)
    a_R_sim = R.RooRealVar("a_R_sim", "a_R_sim", 1, 0.1, 20)
    n_R_sim = R.RooRealVar("n_R_sim", "n_R_sim", 1, 0.1, 20)

    cb_sim = R.RooCrystalBall("cb_sim", "cb_sim", x_mass, mean_sim, sigma_sim, a_L_sim, n_L_sim, a_R_sim, n_R_sim)
    cb_sim.fitTo(RDS_sim, R.RooFit.Save(True))

    #für jeden BDT cut in loop feste werte sigma,... aus Simulation setzen
    mean  = R.RooRealVar("mean",  "mean",  mean_sim.getVal(), mass_min, mass_max)
    sigma = R.RooRealVar("sigma", "sigma", sigma_sim.getVal(), 0.1, 30)

    a_L = R.RooRealVar("a_L", "a_L", a_L_sim.getVal(), 0.1, 20)
    n_L = R.RooRealVar("n_L", "n_L", n_L_sim.getVal(), 0.1, 20)
    a_R = R.RooRealVar("a_R", "a_R", a_R_sim.getVal(), 0.1, 20)
    n_R = R.RooRealVar("n_R", "n_R", n_R_sim.getVal(), 0.1, 20)


    for var in [sigma, a_L, n_L, a_R, n_R]:
        var.setConstant(True)

    #CB auf Daten DDL+DDD anwenden (RDS_data)
    cb_model = R.RooCrystalBall("cb_model", "cb_model", x_mass, mean, sigma, a_L, n_L, a_R, n_R)

    c1 = R.RooRealVar("c1", "Constant term", 0, -1, +1)
    bkg_model = R.RooChebychev("bkg", "Background", x_mass, R.RooArgList(c1))

    n_total = RDS_data.sumEntries()
    nsig = R.RooRealVar("Nsig", "Signal yield", 0.2 * n_total, 0, 1.2 * n_total)
    nbkg = R.RooRealVar("Nbkg", "Background yield", 0.8 * n_total, 0, 1.2 * n_total)

    model = R.RooAddPdf("model", "model", R.RooArgList(cb_model, bkg_model), R.RooArgList(nsig, nbkg))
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

    RDS.plotOn(xframe, R.RooFit.Name("Data"))
    model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name("PDF"))
    model.plotOn(xframe, R.RooFit.Components("Gaussian"), R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("signal"))
    model.plotOn(xframe, R.RooFit.Components("bkg"), R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Background"))

    model.paramOn(xframe,R.RooFit.Parameters(R.RooArgSet(mean, sigma, nsig, nbkg)),
        R.RooFit.Format("NEU", R.RooFit.AutoPrecision(2)),R.RooFit.Layout(0.60, 0.92, 0.88),R.RooFit.ShowConstants(True))

    xframe.GetXaxis().SetTitle(xlabel_root)
    bin_width = (mass_max - mass_min) / 50
    xframe.GetYaxis().SetTitle(f"Candidates / ({bin_width:.2f} MeV/#it{{c}}^{{2}})")

    c = R.TCanvas(f"fit_canvas_{int(cut*100)}", f"Fit Result BDT > {cut:.2f}", 1600, 1000)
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
    c.SaveAs(f"{out_dir}/fit_{fit_variable}_bdtcut_{int(cut*100):02d}.png")

    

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
plt.savefig(f"{out_dir}/fom_vs_bdtcut_{fit_variable}.png")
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
plt.savefig(f"{out_dir}/fom_vs_bdtcut_spline_5_{fit_variable}.png")
plt.close()

print(f"Optimaler (Spline) Cut: {best_cut_spline:.2f} mit FOM = {best_fom_spline:.2f}")