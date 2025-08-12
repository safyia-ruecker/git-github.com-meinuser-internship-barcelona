import ROOT as R
from ROOT import std
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from apd import AnalysisData
from ROOT import RooStats

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

import joblib
model_path = f"Simulation/Plots_zerfall1_DDL"
bdt = joblib.load(f"{model_path}/best_bdt.model")
features = joblib.load(f"{model_path}/selected_features.joblib")


sim_files = ["/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagUp.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagUp.root"]

tree_name1= f"TupleOmegac2XiPiKPi_DDL/DecayTree"
tree_name2= f"TupleOmegac2XiPiKPi_DDD/DecayTree"

variables = ["Omegac_M", "Xi_M", "K_M", "pi_Omegac_1_M", "pi_Omegac_2_M","Xi_PX", "Xi_PY", "Xi_PZ",
    "K_PX", "K_PY", "K_PZ","pi_Omegac_1_PX", "pi_Omegac_1_PY", "pi_Omegac_1_PZ","pi_Omegac_2_PX", "pi_Omegac_2_PY", "pi_Omegac_2_PZ"]


#Filter und BDT cut anwenden
def get_filtered_dataframe(tree_name):
    df = R.RDataFrame(tree_name, sim_files)
    df_filtered = (
        df.Filter("Omegac_BKGCAT==20")
        .Filter("abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000")
        .Filter("K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000")
        .Filter("Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9")
        .Filter("K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1")
        .Filter("Omegac_DIRA_OWNPV > 0.9995")
        .Filter("pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025")
        .Filter("pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7")
        .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")
        .Filter("abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10"))
    return df_filtered

# Wende es auf beide Trees an:
df1 = get_filtered_dataframe(tree_name1)
df2 = get_filtered_dataframe(tree_name2)

df1_np = pd.DataFrame(df1.AsNumpy(columns=features + variables))
df2_np = pd.DataFrame(df2.AsNumpy(columns=features + variables))

df_sim_pd = pd.concat([df1_np, df2_np], ignore_index=True)
print("pd frame Simulation erstellt")


df_sim_pd["bdt_score"] = bdt.predict_proba(df_sim_pd[features])[:, 1]

#BDT cut Simulation
cut_sim = 0.92
df_sim_pd = df_sim_pd[df_sim_pd["bdt_score"] > cut_sim]

# --- M_inv berechnen ---
K_M = 493.68
pi_M = 139.57
Xi_M = 1321.71

#funktion da variablennamen der pi unterschiedlich in run 2 und 3
def Mass_g_and_k(df, pi1, pi2):
    E_Xi = np.sqrt(df["Xi_PX"]**2 + df["Xi_PY"]**2 + df["Xi_PZ"]**2 + df["Xi_M"]**2)
    E_K  = np.sqrt(df["K_PX"]**2 + df["K_PY"]**2 + df["K_PZ"]**2 + K_M**2)
    E_pi1 = np.sqrt(df[f"{pi1}_PX"]**2 + df[f"{pi1}_PY"]**2 + df[f"{pi1}_PZ"]**2 + pi_M**2)
    E_pi2 = np.sqrt(df[f"{pi2}_PX"]**2 + df[f"{pi2}_PY"]**2 + df[f"{pi2}_PZ"]**2 + pi_M**2)

    PX_1 = df["Xi_PX"] + df["K_PX"] + df[f"{pi1}_PX"]
    PY_1 = df["Xi_PY"] + df["K_PY"] + df[f"{pi1}_PY"]
    PZ_1 = df["Xi_PZ"] + df["K_PZ"] + df[f"{pi1}_PZ"]
    PX_2 = df["Xi_PX"] + df["K_PX"] + df[f"{pi2}_PX"]
    PY_2 = df["Xi_PY"] + df["K_PY"] + df[f"{pi2}_PY"]
    PZ_2 = df["Xi_PZ"] + df["K_PZ"] + df[f"{pi2}_PZ"]

    E_tot_1 = E_Xi + E_K + E_pi1
    E_tot_2 = E_Xi + E_K + E_pi2

    M_inv_1 = np.sqrt(E_tot_1**2 - PX_1**2 - PY_1**2 - PZ_1**2)
    M_inv_2 = np.sqrt(E_tot_2**2 - PX_2**2 - PY_2**2 - PZ_2**2)

    df["M_inv_1"] = M_inv_1 - df["Xi_M"] + Xi_M
    df["M_inv_2"] = M_inv_2 - df["Xi_M"] + Xi_M

    df["M_inv_g"] = df[["M_inv_1", "M_inv_2"]].max(axis=1)
    df["M_inv_k"] = df[["M_inv_1", "M_inv_2"]].min(axis=1)

    return df 

df_sim_pd = Mass_g_and_k(df_sim_pd, "pi_Omegac_1", "pi_Omegac_2" )

#binbreite und anzahl festlegen 
#M_inv_g
bin_width = 9
bin_min = 2200
bin_max = 2560
bins = np.arange(bin_min, bin_max + bin_width, bin_width)
#M_inv_k
bin_min_k = 1930
bins_k = np.arange(bin_min_k, bin_max + bin_width, bin_width)

# --- shape mit RooKeysPdf ---

def shape(variable_name, df, xmin, xmax, bins, output_dir="Simulation/Plots_zerfall1_mix"):
    x_range = R.RooRealVar(variable_name, f"{variable_name} [MeV/c^2]", xmin, xmax)
    sim_model = R.RooArgSet(x_range)

    vals = df[variable_name].dropna() #nur gültige werte M_inv in Sim
    vals_cut = vals[(vals >= xmin) & (vals <= xmax)]
    arr = vals_cut.to_numpy(dtype=np.float64) #numpy array von variable (ursprünglich pd spalte) für umwandlung zu Roodataset
    rds = R.RooDataSet.from_numpy({variable_name: arr}, sim_model) #Roodataset erzeugen aus np

    keys_pdf = R.RooKeysPdf(f"keys_pdf_{variable_name}", f"KeysPdf for {variable_name}",
                            x_range, rds, R.RooKeysPdf.NoMirror, 3.0)

    frame = x_range.frame(R.RooFit.Title(f"RooKeysPdf for {variable_name}"),
                          R.RooFit.Bins(len(bins)-1))
    rds.plotOn(frame, R.RooFit.Name("histo"))
    keys_pdf.plotOn(frame, R.RooFit.Name(f"keys_pdf_{variable_name}"))

    canvas = R.TCanvas(f"canvas_{variable_name}", f"canvas_{variable_name}", 800, 600)
    frame.Draw()
    canvas.SaveAs(f"{output_dir}/keys_pdf_{variable_name}_bdt{int(cut_sim*100)}_rho3_n.png")
    canvas.Close()
    return keys_pdf, x_range


bins_g = np.arange(2200, 2560 + bin_width, bin_width)
bins_k = np.arange(1930, 2560 + bin_width, bin_width)

keys_pdf_g, x_var_g = shape("M_inv_g", df_sim_pd, 2200, 2560, bins_g,output_dir="Simulation/Plots_zerfall1_mix")
keys_pdf_k, x_var_k = shape("M_inv_k", df_sim_pd, 1930, 2560, bins_k,output_dir="Simulation/Plots_zerfall1_mix")


#einstellungen
mass = 2695
mass_min, mass_max = mass - 40, mass + 40
cut_run2 = 0.89
cut_run3 = 0.92


# ---------Run2 data --------------------
# #gemeinsame Daten DDL und DDD
# datasets1 = AnalysisData("charm", "hyperon_spectroscopy")
# tree_name1 = "TupleOmegac2XiPiKPi_DDL/DecayTree"
# tree_name2 = "TupleOmegac2XiPiKPi_DDD/DecayTree"

# root_files1 = (
#     datasets1(name="data_xipikpi_16_magdown_job") +
#     datasets1(name="data_xipikpi_17_magdown_job") +
#     datasets1(name="data_xipikpi_18_magdown_job") +
#     datasets1(name="data_xipikpi_16_magup_job") +
#     datasets1(name="data_xipikpi_17_magup_job") +
#     datasets1(name="data_xipikpi_18_magup_job"))

# def get_filtered_dataframe2(tree_name, files):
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

# df1 = get_filtered_dataframe2(tree_name1, root_files1)
# df2 = get_filtered_dataframe2(tree_name2, root_files1)
# print('Filter abgeschlossen')

# columns = features + ["Omegac_M", "Xi_M","Xi_PX", "Xi_PY", "Xi_PZ","K_PX", "K_PY", "K_PZ", "K_M",
#     "pi_Omegac_1_PX", "pi_Omegac_1_PY", "pi_Omegac_1_PZ","pi_Omegac_1_M","pi_Omegac_2_PX", "pi_Omegac_2_PY", "pi_Omegac_2_PZ", "pi_Omegac_2_M"]

# df_run2 = pd.concat([pd.DataFrame(df1.AsNumpy(columns=columns)),pd.DataFrame(df2.AsNumpy(columns=columns))], ignore_index=True)
# print('Gemeinsames pd frame erstellt')

# joblib.dump(df_run2, "Run2_3_mix/df_data_run2_vor_bdt.joblib")

#gespeicherte Daten direkt nehmen
df_run2 = joblib.load("Run2_3_mix/df_data_run2_vor_bdt.joblib")

# bdt cut run 2
df_run2["BDT"] = bdt.predict_proba(df_run2[features])[:, 1]
df_run2 = df_run2[df_run2["BDT"] > cut_run2]
print('BDT cut durchgeführt Run 2')
df_run2= Mass_g_and_k(df_run2, "pi_Omegac_1", "pi_Omegac_2")
print('Spalten M_g und M_k angehangen Run 2')


# ---------Run3 data --------------------

datasets2 = AnalysisData("charm", "hyperons")
root_files2 = (datasets2(name="hyperons_sprucing24c3_up") + datasets2(name="hyperons_sprucing24c4_up") +
    datasets2(name="hyperons_sprucing24c3_down") + datasets2(name="hyperons_sprucing24c4_down"))

tree_name = 'Hlt2Charm_Oc0ToXimKmPipPip_DDL/t'
df = R.RDataFrame(tree_name, root_files2)
df = df.Filter("abs(Oc_M - 2695) < 100 && Oc_PT > 2000")\
            .Filter("K_PT > 400 && pi0_PT > 250 && pi1_PT > 250 && Xi_PT > 1000")\
            .Filter("Oc_VCHI2DOF < 20 && Oc_OWNPVIP < 0.1 && Oc_OWNPVIPCHI2 < 9")\
            .Filter("K_MINIPCHI2 > 1 && pi0_MINIPCHI2 > 1 && pi1_MINIPCHI2 > 1")\
            .Filter("Oc_OWNPVDIRA > 0.9995")\
            .Filter("pi0_ProbNNk < 0.025 && pi1_ProbNNk < 0.025")\
            .Filter("pi0_ProbNNpi > 0.7 && pi1_ProbNNpi > 0.7")\
            .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")\
            .Filter("abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10")
print("Daten geladen und gefiltert Run 3")


#in Run3 andere feature namen
features_rename = {"Omegac_FDCHI2_OWNPV": "Oc_OWNPVFDCHI2", "pi_Omegac_1_ProbNNk": "pi0_ProbNNk",
    "pi_Omegac_2_ProbNNk": "pi1_ProbNNk", "Omegac_DIRA_OWNPV": "Oc_OWNPVDIRA", "K_PIDK": "K_PID_K",
    "pi_Omegac_1_PIDK": "pi0_PID_K", "pi_Omegac_2_PIDK": "pi1_PID_K", "K_ProbNNk": "K_ProbNNk",
    "pi_ProbNNpi": "L_pi_ProbNNpi", "Omegac_ENDVERTEX_CHI2": "Oc_VCHI2DOF"}
features_run3 = [features_rename.get(f, f) for f in features]
inverse_rename = {v: k for k, v in features_rename.items()} #um wieder an Namen Run2 invers zu gelangen (für bdt durchführung)

variables=["Oc_M", "Xi_PX", "Xi_PY", "Xi_PZ", "Xi_M","K_PX", "K_PY", "K_PZ","pi0_PX", "pi0_PY", "pi0_PZ","pi1_PX", "pi1_PY", "pi1_PZ"]

df_run3 = pd.DataFrame(df.AsNumpy(columns=features_run3 + variables))
print("pd frame Daten erstellt")

#bdt cut run 3
df_bdt_input = df_run3.rename(columns=inverse_rename)
df_run3["BDT"] = bdt.predict_proba(df_bdt_input[features])[:, 1]
df_run3 = df_run3[df_run3["BDT"] > cut_run3]
print('BDT cut durchgeführt Run 3')

df_run3= Mass_g_and_k(df_run3, "pi0", "pi1")
print('Spalten M_g und M_k angehangen Run 3')

# ---------------- sweights run 2 und run 3 ermitteln (seperat) --------
def sweights(df, mass_Omegac):

    #roofit variable Omegac_M und M_inv_g/k von Simulation (für shape später)
    roo_var_Oc_M = R.RooRealVar(mass_Omegac, mass_Omegac, mass_min, mass_max)
    roo_vars = R.RooArgSet(roo_var_Oc_M, x_var_g, x_var_k)

    # Fit Oc_M für bestimmung sweights
    fit_mask = (df[mass_Omegac] > mass_min) & (df[mass_Omegac] < mass_max)

    # RooDataSet mit Spalten M_inv k und g
    data_for_rds = {mass_Omegac: df.loc[fit_mask, mass_Omegac].values,"M_inv_g": df.loc[fit_mask, "M_inv_g"].values,"M_inv_k": df.loc[fit_mask, "M_inv_k"].values}

    rdf = R.RDF.FromNumpy(data_for_rds)
    helper = R.RooDataSetHelper("data", "data", roo_vars)
    dataset_helper = rdf.Book(R.std.move(helper), list(data_for_rds.keys()))
    RDS = dataset_helper.GetValue()


    mean = R.RooRealVar("mean", "mean", 2695, mass_min, mass_max)
    sigma = R.RooRealVar("sigma", "sigma", 5, 0.1, 30)
    signal = R.RooGaussian("signal", "signal", roo_var_Oc_M, mean, sigma)
    c1 = R.RooRealVar("c1", "c1", 0, -1, 1)
    bkg = R.RooChebychev("bkg", "bkg", roo_var_Oc_M, R.RooArgList(c1))

    n_total = RDS.sumEntries()
    nsig = R.RooRealVar("Nsig", "Signal yield", 0.01 * n_total, 0, 1.2 * n_total)
    nbkg = R.RooRealVar("Nbkg", "Background yield", 0.99 * n_total, 0, 1.2 * n_total)

    model = R.RooAddPdf("model", "model", R.RooArgList(signal, bkg), R.RooArgList(nsig, nbkg))
    model.fitTo(RDS, R.RooFit.Save())

    sData = RooStats.SPlot("sData", "sData", RDS, model, R.RooArgList(nsig, nbkg)) #hängt Gewichte Nsig_sw an Roodataset 

    return RDS

RDS_2 = sweights(df_run2, "Omegac_M")
RDS_3 = sweights(df_run3, "Oc_M")


cut_expr = "M_inv_g >= 2200 && M_inv_g <= 2560"
cut_expr_k = "M_inv_g >= 1930 && M_inv_g <= 2560"
weighted_data_run2 = R.RooDataSet("weighted_set", "set with weights", RDS_2, RDS_2.get(), cut_expr, "Nsig_sw")
weighted_data_run3 = R.RooDataSet("weighted_set", "set with weights", RDS_3, RDS_3.get(), cut_expr, "Nsig_sw")
weighted_data_run2_k = R.RooDataSet("weighted_set_k", "set with weights_k", RDS_2, RDS_2.get(), cut_expr_k, "Nsig_sw")
weighted_data_run3_k = R.RooDataSet("weighted_set_k", "set with weights_k", RDS_3, RDS_3.get(), cut_expr_k, "Nsig_sw")

# -------- Plots nur keys --------
#Run 2
frame_keys_run2 = x_var_g.frame(R.RooFit.Title("Run 2 - Nur Keys"), R.RooFit.Bins(len(bins)-1))

weighted_data_run2.plotOn(frame_keys_run2,R.RooFit.DataError(R.RooAbsData.SumW2),R.RooFit.Name("data_run2"))


keys_pdf_g.plotOn(frame_keys_run2, R.RooFit.LineColor(R.kGreen+2), R.RooFit.Name("keys_only_run2"))

c_keys2 = R.TCanvas("c_keys2", "Run 2 nur KeysPdf", 800, 600)
frame_keys_run2.Draw()
c_keys2.SaveAs("Run2_3_mix/run2_keys_only.png")


#Run 3
frame_keys_run3 = x_var_g.frame(R.RooFit.Title("Run 3 - Nur Keys"), R.RooFit.Bins(len(bins)-1))

weighted_data_run3.plotOn(frame_keys_run3,R.RooFit.DataError(R.RooAbsData.SumW2),R.RooFit.Name("data_run3"))

keys_pdf_g.plotOn(frame_keys_run3,R.RooFit.LineColor(R.kGreen+2),R.RooFit.Name("keys_only_run3"))

c_keys3 = R.TCanvas("c_keys3", "Run 3 nur KeysPdf", 800, 600)
frame_keys_run3.Draw()
c_keys3.SaveAs("Run2_3_mix/run3_keys_only.png")

#optional: M_inv_k

# Run 2 - M_inv_k
frame_keys_run2_k = x_var_k.frame(R.RooFit.Title("Run 2 - Nur Keys (M_inv_k)"), R.RooFit.Bins(len(bins_k)-1))
weighted_data_run2_k.plotOn(frame_keys_run2_k, R.RooFit.DataError(R.RooAbsData.SumW2), R.RooFit.Name("data_run2_k"))
keys_pdf_k.plotOn(frame_keys_run2_k, R.RooFit.LineColor(R.kBlue+2), R.RooFit.Name("keys_only_run2_k"))
c_keys2_k = R.TCanvas("c_keys2_k", "Run 2 nur KeysPdf M_inv_k", 800, 600)
frame_keys_run2_k.Draw()
c_keys2_k.SaveAs("Run2_3_mix/run2_keys_only_M_k.png")

# Run 3 - M_inv_k
frame_keys_run3_k = x_var_k.frame(R.RooFit.Title("Run 3 - Nur Keys (M_inv_k)"), R.RooFit.Bins(len(bins_k)-1))
weighted_data_run3_k.plotOn(frame_keys_run3_k, R.RooFit.DataError(R.RooAbsData.SumW2), R.RooFit.Name("data_run3_k"))
keys_pdf_k.plotOn(frame_keys_run3_k, R.RooFit.LineColor(R.kBlue+2), R.RooFit.Name("keys_only_run3_k"))
c_keys3_k = R.TCanvas("c_keys3_k", "Run 3 nur KeysPdf M_inv_k", 800, 600)
frame_keys_run3_k.Draw()
c_keys3_k.SaveAs("Run2_3_mix/run3_keys_only_M_k.png")

# --------- simultaneous fit run 2 und run 3 -----------------
x = x_var_g

# Define category
sample = R.RooCategory("sample", "sample")
sample.defineType("run2")
sample.defineType("run3")

# Parameter der Gaussians die anschließend simultan gefittet werden (ggf manche Parameter fixen oder frei lassen)

#gauss 1
mean1 = R.RooRealVar("mean1", "mean1", 2522, 2500, 2540)
sigma1 = R.RooRealVar("sigma1", "sigma1", 10.8, 1, 25)
nsig1 = R.RooRealVar("nsig1", "Yield Gauss1", 0.05, -1.0, 1.0)
# mean1.setConstant(True)
# sigma1.setConstant(True)
gauss1 = R.RooGaussian("gauss1", "Gauss1", x, mean1, sigma1)

#gauss2
mean2 = R.RooRealVar("mean2", "mean2", 2477, 2450, 2490)
sigma2 = R.RooRealVar("sigma2", "sigma2", 22.6, 1, 25)
nsig2 = R.RooRealVar("nsig2", "Yield Gauss2", 0.05, -1.0, 1.0)
# mean2.setConstant(True)
# sigma2.setConstant(True)
gauss2 = R.RooGaussian("gauss2", "Gauss2", x, mean2, sigma2)

#gauss 3
mean3 = R.RooRealVar("mean3", "mean3", 2410, 2300, 2450)
sigma3 = R.RooRealVar("sigma3", "sigma3", 8.6, 1, 25)
nsig3 = R.RooRealVar("nsig3", "Yield Gauss3", 0.05, -1.0 , 1.0)
# mean3.setConstant(True)
# sigma3.setConstant(True)
gauss3 = R.RooGaussian("gauss3", "Gauss3", x, mean3, sigma3)

#gauss 4
mean4 = R.RooRealVar("mean4", "mean4", 2328, 2300, 2400)
sigma4 = R.RooRealVar("sigma4", "sigma4", 7.0, 1, 25)
nsig4 = R.RooRealVar("nsig4", "Yield Gauss4", 0.05, -1.0 , 1.0)
# mean4.setConstant(True)
# sigma4.setConstant(True)
gauss4 = R.RooGaussian("gauss4", "Gauss4", x, mean4, sigma4)

# gemeinsames model für run2 und run3 
#model_total = R.RooAddPdf("model_total", "2Gauss + Keys", R.RooArgList(gauss1, gauss2, keys_pdf_g), R.RooArgList(nsig1, nsig2))
#model_total_3 = R.RooAddPdf("model_total", "2Gauss + Keys", R.RooArgList(gauss1, gauss2, gauss3, keys_pdf_g), R.RooArgList(nsig1, nsig2, nsig3))
model_total = R.RooAddPdf("model_total", "2Gauss + Keys", R.RooArgList(gauss1, gauss2, gauss3, gauss4, keys_pdf_g), R.RooArgList(nsig1, nsig2, nsig3, nsig4))

# kombinierter datensatz roodataset
combData = R.RooDataSet("combData", "combined data", R.RooArgSet(x), R.RooFit.Index(sample),
                        R.RooFit.Import("run2", weighted_data_run2),
                        R.RooFit.Import("run3", weighted_data_run3),
                        R.RooFit.WeightVar("Nsig_sw"))

# Simultaneous pdf für run 2 und 3
simPdf = R.RooSimultaneous("simPdf", "simultaneous pdf", sample)
simPdf.addPdf(model_total, "run2") #hier ggfs anderes H1 model setzen (aktuell 4 Gauss)
simPdf.addPdf(model_total, "run3") #hier auch

# Fit
fitResult = simPdf.fitTo(combData, R.RooFit.PrintLevel(-1), R.RooFit.Save())
fitResult.Print()

#--------- likelihood ratio test --------------------------------------------------
from scipy.stats import chi2, norm

print('H0 = keys, H1 = keys + 4 Gauss:')
# H0
simPdf_0 = R.RooSimultaneous("simPdf_0", "simultaneous null pdf", sample)
simPdf_0.addPdf(keys_pdf_g, "run2") #hier ggf keys_pdf_g,model_total_3 oder anderes H0 model setzen
simPdf_0.addPdf(keys_pdf_g, "run3")

# fitResult_0 = simPdf_0.fitTo(combData, R.RooFit.PrintLevel(-1), R.RooFit.Save()).  #das heir nehmen wenn H0 fit model gewählt (nicht keys)
# nll_0 = fitResult_0.minNll()

nll_0_obj = simPdf_0.createNLL(combData, R.RooFit.Offset(True)) #kein fit weil keine freien parameter bei nur keys
nll_0 = nll_0_obj.getVal()

# H1
fitResult_4_g = fitResult
nll_4_g  = fitResult_4_g.minNll() #negativer loglikelihood wert am minimum

# differenz freie Parameter dof
npar_4_g  = int(simPdf.getParameters(combData).selectByAttrib("Constant", False).getSize())
npar_0 = int(simPdf_0.getParameters(combData).selectByAttrib("Constant", False).getSize())
dof = npar_4_g - npar_0

# LRT
llr = 2.0 * (nll_0 - nll_4_g) #je größer desto besser H1 ggü H0


#p = 1 - chi2.cdf(llr, dof)   # 1-CDF
p = chi2.sf(llr, dof) # 1-CDF
Z = norm.isf(p) #signifikanz #inverse survival funktion ist cdf^-1(1-p) da nur einseitiger test (positive yields)
print(f"Likelihood-Ratiotest: 2*(nll_0 - nll_4g) = {llr:.3f}, dof = {dof}, p = {p:.3e}, Z = {Z:.2f}σ")
#-------------------------------------------------------------------

bin_width = 9
bin_min = 2200
bin_max = 2560
bins = np.arange(bin_min, bin_max + bin_width, bin_width)

# --------- Plot Run 2 ---------------
frame1 = x.frame(R.RooFit.Title("Run 2 Fit"),R.RooFit.Bins(len(bins)-1))
combData.plotOn(frame1, R.RooFit.Cut("sample==sample::run2"), R.RooFit.Name("data_run2"))

# Gesamtes Modell
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"), R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.Name("model_total"),R.RooFit.LineColor(R.kGray+2))

# KeysPdf
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"),R.RooFit.Components("keys_pdf_M_inv_g"),R.RooFit.ProjWData(R.RooArgSet(sample), combData),
              R.RooFit.LineColor(R.kGreen+2),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("keys_pdf_M_inv_g"))

# Gauss1
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"),R.RooFit.Components("gauss1"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kRed),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss1"))

# Gauss2
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"),R.RooFit.Components("gauss2"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kBlue),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss2"))
# Gauss3
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"),R.RooFit.Components("gauss3"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kMagenta),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss3"))

# Gauss4
simPdf.plotOn(frame1, R.RooFit.Slice(sample, "run2"),R.RooFit.Components("gauss4"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kOrange),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss4"))

c1 = R.TCanvas("c1", "Run 2 Fit", 800, 600)
frame1.Draw()

#chi2/ndof
n_params_run2 = int(model_total.getParameters(weighted_data_run2).selectByAttrib("Constant", False).getSize())
chi2_ndof_run2 = frame1.chiSquare("model_total", "data_run2", n_params_run2)
print(f"Chi2/Ndof Run 2: {chi2_ndof_run2:.3f}")


legend1 = R.TLegend(0.12, 0.7, 0.4, 0.88)
legend1.SetBorderSize(0)
legend1.SetFillStyle(0)
legend1.AddEntry(frame1.findObject("data_run2"), "Data", "lep")
legend1.AddEntry(frame1.findObject("gauss1"), "Gauss 1", "l")
legend1.AddEntry(frame1.findObject("gauss2"), "Gauss 2", "l")
legend1.AddEntry(frame1.findObject("gauss3"), "Gauss 3", "l")
legend1.AddEntry(frame1.findObject("gauss4"), "Gauss 4", "l")
legend1.AddEntry(frame1.findObject("keys_pdf_M_inv_g"), "KeysPdf", "l")
legend1.Draw()

legend1.Draw()


#c1.SaveAs("Run2_3_mix/run2_fit_two_gauss.png")
#c1.SaveAs("Run2_3_mix/run2_fit_three_gauss_fixed.png")
c1.SaveAs("Run2_3_mix/run2_fit_four_gauss_4_fixed.png")

# --------- Plot Run 3 ---------------
frame2 = x.frame(R.RooFit.Title("Run 3 Fit"),R.RooFit.Bins(len(bins)-1))
combData.plotOn(frame2,R.RooFit.Cut("sample==sample::run3"),R.RooFit.Name("data_run3"))

# Gesamtes Modell
simPdf.plotOn(frame2,R.RooFit.Slice(sample, "run3"),R.RooFit.ProjWData(R.RooArgSet(sample), combData), R.RooFit.Name("model_total"),R.RooFit.LineColor(R.kGray+2))

# KeysPdf
simPdf.plotOn(frame2, R.RooFit.Slice(sample, "run3"),R.RooFit.Components("keys_pdf_M_inv_g"),R.RooFit.ProjWData(R.RooArgSet(sample), combData),
              R.RooFit.LineColor(R.kGreen+2),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("keys_pdf_M_inv_g"))

# Gauss1
simPdf.plotOn(frame2, R.RooFit.Slice(sample, "run3"),R.RooFit.Components("gauss1"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kRed),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss1"))

# Gauss2
simPdf.plotOn(frame2, R.RooFit.Slice(sample, "run3"),R.RooFit.Components("gauss2"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kBlue),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss2"))
# Gauss3
simPdf.plotOn(frame2, R.RooFit.Slice(sample, "run3"),R.RooFit.Components("gauss3"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kMagenta),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss3"))

# Gauss4
simPdf.plotOn(frame2, R.RooFit.Slice(sample, "run3"),R.RooFit.Components("gauss4"),
              R.RooFit.ProjWData(R.RooArgSet(sample), combData),R.RooFit.LineColor(R.kOrange),R.RooFit.LineStyle(R.kDashed),R.RooFit.Name("gauss4"))

c2 = R.TCanvas("c2", "Run 3 Fit", 800, 600)
frame2.Draw()

#chi2/ndof
n_params_run3 = int(model_total.getParameters(weighted_data_run3).selectByAttrib("Constant", False).getSize())
chi2_ndof_run3 = frame2.chiSquare("model_total", "data_run3", n_params_run3)
print(f"Chi2/Ndof Run 3: {chi2_ndof_run3:.3f}")


legend2 = R.TLegend(0.12, 0.7, 0.4, 0.88)
legend2.SetBorderSize(0)
legend2.SetFillStyle(0)
legend2.AddEntry(frame2.findObject("data_run3"), "Data", "lep")
legend2.AddEntry(frame2.findObject("gauss1"), "Gauss 1", "l")
legend2.AddEntry(frame2.findObject("gauss2"), "Gauss 2", "l")
legend2.AddEntry(frame2.findObject("gauss3"), "Gauss 3", "l")
legend2.AddEntry(frame2.findObject("gauss4"), "Gauss 4", "l")
legend2.AddEntry(frame2.findObject("keys_pdf_M_inv_g"), "KeysPdf", "l")
legend2.Draw()


#c2.SaveAs("Run2_3_mix/run3_fit_two_gauss.png")
#c2.SaveAs("Run2_3_mix/run3_fit_three_gauss_fixed.png")
c2.SaveAs("Run2_3_mix/run3_fit_four_gauss_4_fixed.png")
