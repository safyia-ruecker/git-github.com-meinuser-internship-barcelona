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
cut = 0.92  #das hier ggf ändern mit cuts wo ich parameter definiert habe
out_dir = "Simulation/Plots_zerfall1_mix"
mass = 2695
mass_min, mass_max = mass - 40, mass + 40

# Dictionary mit Parametern aus Simulation je nach Cut
cb_params_by_cut = {0.88: {"mean": 2696.39,"sigma": 5.82,"a_L": 2.31,"n_L": 1.8,"a_R": 1.41,"n_R": 14},
    0.90: {"mean": 2696.42,"sigma": 5.80,"a_L": 2.35,"n_L": 1.9,"a_R": 1.42,"n_R": 12},
    0.92: {"mean": 2696.41,"sigma": 5.80,"a_L": 2.37,"n_L": 1.8,"a_R": 1.44,"n_R": 11},
    0.93: {"mean": 2695.38,"sigma": 5.78,"a_L": 2.53,"n_L": 1.4,"a_R": 1.39,"n_R": 11},
    0.94: {"mean": 2696.36,"sigma": 5.88,"a_L": 2.77,"n_L": 0.9,"a_R": 1.42,"n_R": 10},
    0.95: {"mean": 2695.385,"sigma": 5.82,"a_L": 2.63,"n_L": 1.13,"a_R": 1.35,"n_R": 15},
    0.98: {"mean": 2696.43,"sigma": 5.89,"a_L": 2.91,"n_L": 0.7,"a_R": 1.35,"n_R": 11}}

#parameter fest je nach cut wählen
try:
    cb = cb_params_by_cut[cut]
except KeyError:
    raise ValueError(f"Keine CB-Parameter für cut={cut} gefunden")

mean_cb  = cb["mean"]
sigma_cb = cb["sigma"]
a_L_cb   = cb["a_L"]
n_L_cb   = cb["n_L"]
a_R_cb   = cb["a_R"]
n_R_cb   = cb["n_R"]



# bdt und features laden
bdt = joblib.load("Simulation/Plots_zerfall1_DDL/best_bdt.model")
features = joblib.load("Simulation/Plots_zerfall1_DDL/selected_features.joblib")

#beim 1.Mal die Daten hier neu laden
# #gemeinsame Daten DDL und DDD Run 2
# datasets = AnalysisData("charm", "hyperon_spectroscopy")
# tree_name1 = "TupleOmegac2XiPiKPi_DDL/DecayTree"
# tree_name2 = "TupleOmegac2XiPiKPi_DDD/DecayTree"

# root_files = (
#     datasets(name="data_xipikpi_16_magdown_job") +
#     datasets(name="data_xipikpi_17_magdown_job") +
#     datasets(name="data_xipikpi_18_magdown_job") +
#     datasets(name="data_xipikpi_16_magup_job") +
#     datasets(name="data_xipikpi_17_magup_job") +
#     datasets(name="data_xipikpi_18_magup_job"))

# def get_filtered_dataframe(tree_name, files):
#     df = R.RDataFrame(tree_name, files)
#     df_filtered = (df
#         .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")
#         .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")
#         .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
#         .Filter("K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1")
#         .Filter("Omegac_DIRA_OWNPV > 0.9995")
#         .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025")
#         .Filter("pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7")
#         .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")
#         .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))
#     return df_filtered

# df1 = get_filtered_dataframe(tree_name1, root_files)
# df2 = get_filtered_dataframe(tree_name2, root_files)
# print('Filter abgeschlossen')

# columns = features + ["Omegac_M", "Xi_M","Xi_PX", "Xi_PY", "Xi_PZ","K_PX", "K_PY", "K_PZ", "K_M",
#     "pi_Omegac_1_PX", "pi_Omegac_1_PY", "pi_Omegac_1_PZ","pi_Omegac_1_M","pi_Omegac_2_PX", "pi_Omegac_2_PY", "pi_Omegac_2_PZ", "pi_Omegac_2_M"]

# df_data = pd.concat([pd.DataFrame(df1.AsNumpy(columns=columns)),pd.DataFrame(df2.AsNumpy(columns=columns))], ignore_index=True)
# print('Gemeinsames pd frame erstellt')
# joblib.dump(df_data, f"{out_dir}/df_data_vor_bdt.joblib")

#gespeicherte Daten direkt nehmen
df_data = joblib.load(f"Simulation/Plots_zerfall1_mix/df_data_vor_bdt.joblib")

# bdt cut
df_data["BDT"] = bdt.predict_proba(df_data[features])[:, 1]
df_data = df_data[df_data["BDT"] > cut]
print('BDT cut durchgeführt')

# --- M_inv berechnen ---
Xi_M = 1321.71   
K_M  = 493.677

E_Xi = np.sqrt(df_data["Xi_PX"]**2 + df_data["Xi_PY"]**2 + df_data["Xi_PZ"]**2 + df_data["Xi_M"]**2)
E_K  = np.sqrt(df_data["K_PX"]**2 + df_data["K_PY"]**2 + df_data["K_PZ"]**2 + df_data["K_M"]**2)
E_pi1 = np.sqrt(df_data["pi_Omegac_1_PX"]**2 + df_data["pi_Omegac_1_PY"]**2 + df_data["pi_Omegac_1_PZ"]**2 + df_data["pi_Omegac_1_M"]**2)
E_pi2 = np.sqrt(df_data["pi_Omegac_2_PX"]**2 + df_data["pi_Omegac_2_PY"]**2 + df_data["pi_Omegac_2_PZ"]**2 + df_data["pi_Omegac_2_M"]**2)

PX_1 = df_data["Xi_PX"] + df_data["K_PX"] + df_data["pi_Omegac_1_PX"]
PY_1 = df_data["Xi_PY"] + df_data["K_PY"] + df_data["pi_Omegac_1_PY"]
PZ_1 = df_data["Xi_PZ"] + df_data["K_PZ"] + df_data["pi_Omegac_1_PZ"]
PX_2 = df_data["Xi_PX"] + df_data["K_PX"] + df_data["pi_Omegac_2_PX"]
PY_2 = df_data["Xi_PY"] + df_data["K_PY"] + df_data["pi_Omegac_2_PY"]
PZ_2 = df_data["Xi_PZ"] + df_data["K_PZ"] + df_data["pi_Omegac_2_PZ"]

E_tot_1 = E_Xi + E_K + E_pi1
E_tot_2 = E_Xi + E_K + E_pi2

M_inv_1 = np.sqrt(E_tot_1**2 - PX_1**2 - PY_1**2 - PZ_1**2)
M_inv_2 = np.sqrt(E_tot_2**2 - PX_2**2 - PY_2**2 - PZ_2**2)

df_data["M_inv_1"] = M_inv_1 - df_data["Xi_M"] + Xi_M
df_data["M_inv_2"] = M_inv_2 - df_data["Xi_M"] + Xi_M

df_data["M_inv_g"] = df_data[["M_inv_1", "M_inv_2"]].max(axis=1)
df_data["M_inv_k"] = df_data[["M_inv_1", "M_inv_2"]].min(axis=1)

# optionaler teil mit invarianter masse Xi pi und K pi (Resonazen)

#Xi Pi
PX_XiPi1 = df_data["Xi_PX"] + df_data["pi_Omegac_1_PX"]
PY_XiPi1 = df_data["Xi_PY"] + df_data["pi_Omegac_1_PY"]
PZ_XiPi1 = df_data["Xi_PZ"] + df_data["pi_Omegac_1_PZ"]

PX_XiPi2 = df_data["Xi_PX"] + df_data["pi_Omegac_2_PX"]
PY_XiPi2 = df_data["Xi_PY"] + df_data["pi_Omegac_2_PY"]
PZ_XiPi2 = df_data["Xi_PZ"] + df_data["pi_Omegac_2_PZ"]

E_XiPi1 = E_Xi + E_pi1
E_XiPi2 = E_Xi + E_pi2

M_XiPi1 = np.sqrt(E_XiPi1**2 - PX_XiPi1**2 - PY_XiPi1**2 - PZ_XiPi1**2)
M_XiPi2 = np.sqrt(E_XiPi2**2 - PX_XiPi2**2 - PY_XiPi2**2 - PZ_XiPi2**2)

df_data["M_XiPi1"] = M_XiPi1 - df_data["Xi_M"] + Xi_M
df_data["M_XiPi2"] = M_XiPi2 - df_data["Xi_M"] + Xi_M


df_data["M_XiPi_g"] = df_data[["M_XiPi1", "M_XiPi2"]].max(axis=1)
df_data["M_XiPi_k"] = df_data[["M_XiPi1", "M_XiPi2"]].min(axis=1)

#K pi
PX_KPi1 = df_data["K_PX"] + df_data["pi_Omegac_1_PX"]
PY_KPi1 = df_data["K_PY"] + df_data["pi_Omegac_1_PY"]
PZ_KPi1 = df_data["K_PZ"] + df_data["pi_Omegac_1_PZ"]

PX_KPi2 = df_data["K_PX"] + df_data["pi_Omegac_2_PX"]
PY_KPi2 = df_data["K_PY"] + df_data["pi_Omegac_2_PY"]
PZ_KPi2 = df_data["K_PZ"] + df_data["pi_Omegac_2_PZ"]

E_KPi1 = E_K + E_pi1
E_KPi2 = E_K + E_pi2

M_KPi1 = np.sqrt(E_KPi1**2 - PX_KPi1**2 - PY_KPi1**2 - PZ_KPi1**2)
M_KPi2 = np.sqrt(E_KPi2**2 - PX_KPi2**2 - PY_KPi2**2 - PZ_KPi2**2)

df_data["M_KPi1"] = M_KPi1 - df_data["K_M"] + K_M
df_data["M_KPi2"] = M_KPi2 - df_data["K_M"] + K_M


df_data["M_KPi_g"] = df_data[["M_KPi1", "M_KPi2"]].max(axis=1)
df_data["M_KPi_k"] = df_data[["M_KPi1", "M_KPi2"]].min(axis=1)


#------ fit Omegac_M mit gewähltem bdt cut ----------
x_mass = R.RooRealVar("Omegac_M", "Omegac_M", mass_min, mass_max)
roo_vars = R.RooArgSet(x_mass)

fit_mask = (df_data["Omegac_M"] > mass_min) & (df_data["Omegac_M"] < mass_max) #fit nur in dem bereich 
rdf = R.RDF.FromNumpy({"Omegac_M": df_data.loc[fit_mask, "Omegac_M"].values})

helper = R.RooDataSetHelper("data", "data", roo_vars)
dataset_helper = rdf.Book(R.std.move(helper), ["Omegac_M"])
RDS = dataset_helper.GetValue()
#CB mit festen Parametern aus Simulation
mean = R.RooRealVar("mean", "mean", mean_cb, mass_min, mass_max)
sigma = R.RooRealVar("sigma", "sigma", sigma_cb, 0.1, 30)
a_L = R.RooRealVar("a_L", "a_L", a_L_cb, 0.1, 20)
n_L = R.RooRealVar("n_L", "n_L", n_L_cb, 0.1, 20)
a_R = R.RooRealVar("a_R", "a_R", a_R_cb, 0.1, 20)
n_R = R.RooRealVar("n_R", "n_R", n_R_cb, 0.1, 20)

for var in [sigma, a_L, n_L, a_R, n_R]:
    var.setConstant(True)

signal = R.RooCrystalBall("cb_model", "cb_model", x_mass, mean, sigma, a_L, n_L, a_R, n_R)
c1 = R.RooRealVar("c1", "c1", 0, -1, 1)
bkg = R.RooChebychev("bkg", "bkg", x_mass, R.RooArgList(c1))

n_total = RDS.sumEntries()
nsig = R.RooRealVar("Nsig", "Signal yield", 0.2 * n_total, 0, 1.2 * n_total)
nbkg = R.RooRealVar("Nbkg", "Background yield", 0.8 * n_total, 0, 1.2 * n_total)

model = R.RooAddPdf("model", "model", R.RooArgList(signal, bkg), R.RooArgList(nsig, nbkg))
model.fitTo(RDS, R.RooFit.Save())
print('Fit Omegac_M durchgeführt')

#s weights ermitteln
sData = RooStats.SPlot("sData", "sData", RDS, model, R.RooArgList(nsig, nbkg)) #fügt gewichte sweight als neue spalte in den RDS_data hinzu:"N_{sig}_sw" 
# --- weight liste ---
weights = []#vom signal
bkg_weights = []
weight_sum = []

for i in range(RDS.numEntries()):
    obs = RDS.get(i)
    sig_w = obs.getRealValue("Nsig_sw")
    bkg_w = obs.getRealValue("Nbkg_sw")
    weights.append(sig_w)
    bkg_weights.append(bkg_w)
    weight_sum.append(sig_w + bkg_w)


pd_sweight = pd.DataFrame({'w_sig' : weights, 'w_bkg': bkg_weights,'w_sum': weight_sum})
print("Min/Max w_sum:", pd_sweight.w_sum.min(), pd_sweight.w_sum.max())


#index der events im Fitbereich damit weight und daten zueinander passen
fit_indices = df_data.index[fit_mask]
w_sig = pd.Series(weights, index=fit_indices)

df_data["w_sig"] = 0.0
df_data.loc[fit_indices, "w_sig"] = w_sig #spalte weights an dataframe in fit bereich gehängt

print('sweights ermittelt')
print("Beispiele sWeight:", weights[:10])

#hist der summe der weights (solte um 1 liegen)
plt.figure()
plt.hist(pd_sweight["w_sum"], bins=50, histtype='step')
plt.xlabel("w_sig  +  w_bkg")
plt.ylabel("Ereignisse")
plt.title("Verteilung der Summe der sWeights")
plt.tight_layout()
plt.savefig(f'{out_dir}/wSum_{int(cut*100)}.png')
plt.close()


def hists_weighted(particle, unit):
    #events mit gültigem sweight
    valid = df_data["w_sig"].notna()
    data = df_data.loc[valid, particle]
    weights = df_data.loc[valid, "w_sig"]

    bins = np.linspace(1930, 2570, 50)

    plt.figure()
    plt.hist(data, bins=bins, weights=weights, color='green', histtype='step')
    plt.xlabel(rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ {unit}') 
    plt.ylabel('Gewichtete Häufigkeit')
    plt.title(f'{particle} (sweighted, BDT > {cut})')

    if particle == "M_inv_g":
        for x in [2470, 2380, 2250]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_inv_k":
        for x in [2250, 2380, 2470]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)

    plt.tight_layout()
    plt.savefig(f'{out_dir}/{particle}_sweighted_50b_{int(cut*100)}.png')
    plt.close()



hists_weighted('M_inv_g', '[MeV/$c^2$]')
hists_weighted('M_inv_k', '[MeV/$c^2$]')


#------ errorbar plotten -----
def errorbar_weighted(particle, unit, bin_range, xlabel):
    valid = df_data["w_sig"].notna()
    data = df_data.loc[valid, particle]
    weights = df_data.loc[valid, "w_sig"]

    bins = np.linspace(bin_range[0], bin_range[1], 50)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    hist, _ = np.histogram(data, bins=bins, weights=weights)
    hist_sq, _ = np.histogram(data, bins=bins, weights=weights**2)
    errors = np.sqrt(hist_sq)

    plt.figure()
    plt.errorbar(bin_centers, hist, yerr=errors, fmt='o', capsize=2)
    plt.xlabel(xlabel)
    plt.ylabel('Gewichtete Häufigkeit')
    plt.title(f'{particle} (sweighted, BDT > {cut})')

    plt.xlim(bin_range)
    if particle == "M_inv_g":
        for x in [2470, 2380, 2250]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_inv_k":
        for x in [2250, 2380, 2470]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_XiPi_g":
        for x in [1530, 1820]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_XiPi_k":
        for x in [1530]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_KPi_k":
        for x in [700, 892]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    elif particle == "M_KPi_g":
        for x in [892]:
            plt.axvline(x=x, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{particle}_sweighted_errorbar_50b_{int(cut*100)}.png')
    plt.close()


errorbar_weighted('M_inv_g', '[MeV/$c^2$]',(1930, 2570), rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]' )
errorbar_weighted('M_inv_k', '[MeV/$c^2$]',(1930, 2570), rf'$m(\Xi^{{-}}\,\pi^{{+}},K^{{-}}) - m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]' )

#optional XiPi
errorbar_weighted("M_XiPi_g", "[MeV/$c^2$]", (1450,1950), rf"$m(\Xi^- \pi^+)- m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]")
errorbar_weighted("M_XiPi_k", "[MeV/$c^2$]", (1450,1950), rf"$m(\Xi^- \pi^+)- m(\Xi^{{-}}) + 1321.71$ [MeV/$c^2$]")

#optional KPi
errorbar_weighted("M_KPi_g", "[MeV/$c^2$]", (600,1300), rf"$m(K^- \pi^+)- m(K^{{-}}) + 493.677$ [MeV/$c^2$]")
errorbar_weighted("M_KPi_k", "[MeV/$c^2$]", (600,1300), rf"$m(K^- \pi^+)- m(K^{{-}}) + 493.677$ [MeV/$c^2$]")