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

# beide trees
df1 = get_filtered_dataframe(tree_name1)
df2 = get_filtered_dataframe(tree_name2)

df1_np = pd.DataFrame(df1.AsNumpy(columns=features + variables))
df2_np = pd.DataFrame(df2.AsNumpy(columns=features + variables))

df_sim_pd = pd.concat([df1_np, df2_np], ignore_index=True)
print("pd frame Simulation erstellt")


df_sim_pd["bdt_score"] = bdt.predict_proba(df_sim_pd[features])[:, 1]
df1_np["bdt_score"] = bdt.predict_proba(df1_np[features])[:, 1]
df2_np["bdt_score"] = bdt.predict_proba(df2_np[features])[:, 1]

#BDT cut Simulation
cut_sim = 0.92
df_sim_pd = df_sim_pd[df_sim_pd["bdt_score"] > cut_sim]
df1_np = df1_np[df1_np["bdt_score"] > cut_sim]
# df2_np = df2_np[df2_np["bdt_score"] > cut_sim]

# --- M_inv berechnen ---
Xi_M = 1321.71

E_Xi = np.sqrt(df_sim_pd["Xi_PX"]**2 + df_sim_pd["Xi_PY"]**2 + df_sim_pd["Xi_PZ"]**2 + df_sim_pd["Xi_M"]**2)
E_K  = np.sqrt(df_sim_pd["K_PX"]**2 + df_sim_pd["K_PY"]**2 + df_sim_pd["K_PZ"]**2 + df_sim_pd["K_M"]**2)
E_pi1 = np.sqrt(df_sim_pd["pi_Omegac_1_PX"]**2 + df_sim_pd["pi_Omegac_1_PY"]**2 + df_sim_pd["pi_Omegac_1_PZ"]**2 + df_sim_pd["pi_Omegac_1_M"]**2)
E_pi2 = np.sqrt(df_sim_pd["pi_Omegac_2_PX"]**2 + df_sim_pd["pi_Omegac_2_PY"]**2 + df_sim_pd["pi_Omegac_2_PZ"]**2 + df_sim_pd["pi_Omegac_2_M"]**2)

PX_1 = df_sim_pd["Xi_PX"] + df_sim_pd["K_PX"] + df_sim_pd["pi_Omegac_1_PX"]
PY_1 = df_sim_pd["Xi_PY"] + df_sim_pd["K_PY"] + df_sim_pd["pi_Omegac_1_PY"]
PZ_1 = df_sim_pd["Xi_PZ"] + df_sim_pd["K_PZ"] + df_sim_pd["pi_Omegac_1_PZ"]
PX_2 = df_sim_pd["Xi_PX"] + df_sim_pd["K_PX"] + df_sim_pd["pi_Omegac_2_PX"]
PY_2 = df_sim_pd["Xi_PY"] + df_sim_pd["K_PY"] + df_sim_pd["pi_Omegac_2_PY"]
PZ_2 = df_sim_pd["Xi_PZ"] + df_sim_pd["K_PZ"] + df_sim_pd["pi_Omegac_2_PZ"]

E_tot_1 = E_Xi + E_K + E_pi1
E_tot_2 = E_Xi + E_K + E_pi2

M_inv_1 = np.sqrt(E_tot_1**2 - PX_1**2 - PY_1**2 - PZ_1**2)
M_inv_2 = np.sqrt(E_tot_2**2 - PX_2**2 - PY_2**2 - PZ_2**2)

df_sim_pd["M_inv_1"] = M_inv_1 - df_sim_pd["Xi_M"] + Xi_M
df_sim_pd["M_inv_2"] = M_inv_2 - df_sim_pd["Xi_M"] + Xi_M

df_sim_pd["M_inv_g"] = df_sim_pd[["M_inv_1", "M_inv_2"]].max(axis=1)
df_sim_pd["M_inv_k"] = df_sim_pd[["M_inv_1", "M_inv_2"]].min(axis=1)

#ggf nur ddl daten
df1_np["M_inv_1"] = M_inv_1 - df1_np["Xi_M"] + Xi_M
df1_np["M_inv_2"] = M_inv_2 - df1_np["Xi_M"] + Xi_M

df1_np["M_inv_g"] = df1_np[["M_inv_1", "M_inv_2"]].max(axis=1)
df1_np["M_inv_k"] = df1_np[["M_inv_1", "M_inv_2"]].min(axis=1)


#binbreite und anzahl festlegen 
bin_width = 9
bin_min = 2200
bin_max = 2560
bins = np.arange(bin_min, bin_max + bin_width, bin_width)


# --- hists für M_inv erzeugen ---

def plot_histograms(df, variables, output_dir="Simulation/Plots_zerfall1_mix"):
    for var in variables:
        data = df[var].dropna()
        plt.figure()
        plt.hist(data, bins=bins, histtype='step', linewidth=1.5, color='blue')
        plt.xlabel(var)
        plt.ylabel("Candidates / bin")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{var}_sim_hist_70b_{int(cut_sim*100)}_n.png")
        plt.close()


mass_vars = ["M_inv_1", "M_inv_2", "M_inv_g", "M_inv_k"]

plot_histograms(df_sim_pd, mass_vars)


# --- shape mit RooKeysPdf ---
def shape(variable_name, df, output_dir="Simulation/Plots_zerfall1_mix"):
    x_range = R.RooRealVar(variable_name, f"{variable_name} [MeV/c^2]", 2200, 2560) #negativer sweightpunkt rechts weg
    sim_model = R.RooArgSet(x_range)
    
    # Roodataset
    vals = df[variable_name].dropna() #nur gültige werte M_inv in Sim
    vals_cut = vals[(vals >= 2200) & (vals <= 2560)] #negativer sweightpunkt rechts weg und nullpunkte links weniger
    arr = vals_cut.to_numpy(dtype=np.float64) #numpy array von variable (ursprünglich pd spalte) für umwandlung zu Roodataset
    rds = R.RooDataSet.from_numpy({variable_name: arr}, sim_model) #Roodataset erzeugen aus np

    
    # RooKeysPdf
    keys_pdf = R.RooKeysPdf(f"keys_pdf_{variable_name}", f"KeysPdf for {variable_name}", x_range, rds, R.RooKeysPdf.NoMirror, 3.0)

    #Plot
    frame = x_range.frame(R.RooFit.Title(f"RooKeysPdf for {variable_name}"), R.RooFit.Bins(len(bins)-1))
    rds.plotOn(frame, R.RooFit.Name("histo"))
    keys_pdf.plotOn(frame, R.RooFit.Name(f"keys_pdf_{variable_name}"))

    canvas = R.TCanvas(f"canvas_{variable_name}", f"canvas_{variable_name}", 800, 600)
    frame.Draw()

    canvas.SaveAs(f"{output_dir}/keys_pdf_{variable_name}_bdt{int(cut_sim*100)}_rho3_n.png")
    canvas.Close()

    return keys_pdf, x_range

keys_pdf_g, x_var_g = shape("M_inv_g", df_sim_pd, output_dir="Simulation/Plots_zerfall1_mix")
keys_pdf_k, x_var_k = shape("M_inv_k", df_sim_pd, output_dir="Simulation/Plots_zerfall1_mix")

keys_pdf_g_ddl, x_var_g_ddl = shape("M_inv_g", df1_np, output_dir="Simulation/Plots_zerfall1_DDL")
keys_pdf_k_ddl, x_var_k_ddl = shape("M_inv_k", df1_np, output_dir="Simulation/Plots_zerfall1_DDL")

# keys_pdf_g_ddd, x_var_g_ddd = shape("M_inv_g", df2_np, output_dir="Simulation/Plots_zerfall1_DDD")
# keys_pdf_k_ddd, x_var_k_ddd = shape("M_inv_k", df2_np, output_dir="Simulation/Plots_zerfall1_DDD")


# ---------Run3 data --------------------
#einstellungen
mass = 2695
mass_min, mass_max = mass - 40, mass + 40
#cut_values = [0.90, 0.92, 0.95, 0.97, 0.98]
cut_values = [0.92]

datasets = AnalysisData("charm", "hyperons")
root_files = (datasets(name="hyperons_sprucing24c3_up") + datasets(name="hyperons_sprucing24c4_up") +
    datasets(name="hyperons_sprucing24c3_down") + datasets(name="hyperons_sprucing24c4_down"))

tree_name = 'Hlt2Charm_Oc0ToXimKmPipPip_DDL/t'
df = R.RDataFrame(tree_name, root_files)
df = df.Filter("abs(Oc_M - 2695) < 100 && Oc_PT > 2000")\
            .Filter("K_PT > 400 && pi0_PT > 250 && pi1_PT > 250 && Xi_PT > 1000")\
            .Filter("Oc_VCHI2DOF < 20 && Oc_OWNPVIP < 0.1 && Oc_OWNPVIPCHI2 < 9")\
            .Filter("K_MINIPCHI2 > 1 && pi0_MINIPCHI2 > 1 && pi1_MINIPCHI2 > 1")\
            .Filter("Oc_OWNPVDIRA > 0.9995")\
            .Filter("pi0_ProbNNk < 0.025 && pi1_ProbNNk < 0.025")\
            .Filter("pi0_ProbNNpi > 0.7 && pi1_ProbNNpi > 0.7")\
            .Filter("K_ProbNNk > 0.6 && K_ProbNNpi < 0.3")\
            .Filter("abs(Xi_M - 1321) < 15 && abs(L_M - 1115) < 10")
print("Daten geladen und gefiltert")


#in Run3 andere feature namen
features_rename = {"Omegac_FDCHI2_OWNPV": "Oc_OWNPVFDCHI2", "pi_Omegac_1_ProbNNk": "pi0_ProbNNk",
    "pi_Omegac_2_ProbNNk": "pi1_ProbNNk", "Omegac_DIRA_OWNPV": "Oc_OWNPVDIRA", "K_PIDK": "K_PID_K",
    "pi_Omegac_1_PIDK": "pi0_PID_K", "pi_Omegac_2_PIDK": "pi1_PID_K", "K_ProbNNk": "K_ProbNNk",
    "pi_ProbNNpi": "L_pi_ProbNNpi", "Omegac_ENDVERTEX_CHI2": "Oc_VCHI2DOF"}
features_run3 = [features_rename.get(f, f) for f in features]
inverse_rename = {v: k for k, v in features_rename.items()} #um wieder an Namen Run2 invers zu gelangen (für bdt durchführung)

variables=["Oc_M", "Xi_PX", "Xi_PY", "Xi_PZ", "Xi_M","K_PX", "K_PY", "K_PZ","pi0_PX", "pi0_PY", "pi0_PZ","pi1_PX", "pi1_PY", "pi1_PZ"]

df_pd = pd.DataFrame(df.AsNumpy(columns=features_run3 + variables))
print("pd frame Daten erstellt")

#bdt spalte (mit namen aus run2)
df_bdt_input = df_pd.rename(columns=inverse_rename)
df_pd["BDT"] = bdt.predict_proba(df_bdt_input[features])[:, 1]


K_M = 493.68
pi_M = 139.57
Xi_M = 1321.71

def compare_keys_pdf_to_data(keys_pdf, RDS, variable_name,cut,x, output_dir="Run3/Plots_Oc_zerfall1"):
    import os
    os.makedirs(output_dir, exist_ok=True)
    x.setRange("fit_range", 2200, 2560)

    # daten mit sweights
    cut_expr = f"{variable_name} >= 2200 && {variable_name} <= 2560"
    weighted_data = R.RooDataSet("weighted_set", "set with weights", RDS , RDS.get(), cut_expr, "Nsig_sw")

    # --- Fit nur mit KeysPdf von Simulation ---
    result_keys = keys_pdf.fitTo(weighted_data, R.RooFit.SumW2Error(True), R.RooFit.Save())

    frame1 = x.frame(R.RooFit.Title(f"Fit Key_Sim ({variable_name})"), R.RooFit.Bins(len(bins)-1))
    weighted_data.plotOn(frame1, R.RooFit.DataError(R.RooAbsData.SumW2), R.RooFit.Name("data"))
    keys_pdf.plotOn(frame1)


    canvas1 = R.TCanvas(f"canvas_{variable_name}_keys", f"canvas_{variable_name}_keys", 800, 600)
    frame1.Draw()
    canvas1.SaveAs(f"{output_dir}/{variable_name}_key_cut{int(cut*100)}_n.png")
    canvas1.Close()


def gauss_positions(keys_pdf, RDS, variable_name, x, output_dir="Run3/Plots_Oc_zerfall1/one_gauss_plots"):
    os.makedirs(output_dir, exist_ok=True)
    
    means = np.linspace(2200, 2560, 50) # 50 gauss positionen in intervall
    chi2_ndof_list = []

    x.setRange("fit_range", 2200, 2560)
    cut_expr = f"{variable_name} >= 2200 && {variable_name} <= 2560"
    weighted_data = R.RooDataSet("weighted_set", "set with weights", RDS , RDS.get(), cut_expr, "Nsig_sw")

    for mean_val in means:
        #festen mean und sigma setzen
        mean = R.RooRealVar(f"mean_{mean_val:.1f}", "mean", mean_val, 2200, 2560)
        sigma = R.RooRealVar(f"sigma_{mean_val:.1f}", "sigma", 5, 1, 100) #ggf andere sigmas ausprobieren
        sigma.setConstant(True)
        mean.setConstant(True)

        gauss = R.RooGaussian(f"gauss_{mean_val:.1f}", "Gaussian", x, mean, sigma)
        nsig_g = R.RooRealVar(f"nsig_g_{mean_val:.1f}", "Signal Gauss", 0.05, 0.0, 1.0)

        model = R.RooAddPdf(f"model_{mean_val:.1f}", "keys + gauss", R.RooArgList(gauss, keys_pdf), R.RooArgList(nsig_g))

        #fit
        result = model.fitTo(weighted_data, R.RooFit.SumW2Error(True), R.RooFit.Save())
        result.Print()


        #Plots
        frame = x.frame(R.RooFit.Title(f"Mean={mean_val:.1f}"), R.RooFit.Bins(len(bins)-1))
        weighted_data.plotOn(frame, R.RooFit.DataError(R.RooAbsData.SumW2),R.RooFit.Name("data"))
        model.plotOn(frame,R.RooFit.Name("total_pdf"))
        model.plotOn(frame, R.RooFit.Components(keys_pdf.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kGreen+2))
        model.plotOn(frame, R.RooFit.Components(gauss.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kRed))

        n_params = int(model.getParameters(weighted_data).selectByAttrib("Constant", False).getSize())
        chi2ndof = frame.chiSquare("total_pdf","data",n_params) #macht automatisch Chi2/ndof mit ndof=n_bins-n_params

        chi2_ndof_list.append((mean_val, chi2ndof))

        tex = R.TLatex()
        tex.SetNDC(True)
        tex.SetTextFont(132)
        tex.SetTextSize(0.03)
        tex.DrawLatex(0.15, 0.85, r"#chi^{2}/ndof = " + f"{chi2ndof:.3f}")
        frame.addObject(tex)

        canvas = R.TCanvas(f"canvas_{variable_name}_mean{int(mean_val)}", f"canvas_{variable_name}_mean{int(mean_val)}", 800, 600)
        frame.Draw()
        canvas.SaveAs(f"{output_dir}/scan_mean{int(mean_val)}_{variable_name}_s5_n.png")
        canvas.Close()

    # Chi2/Ndof Plot
    means_arr, chi2_ndof_arr = zip(*chi2_ndof_list)
    plt.figure()
    plt.plot(means_arr, chi2_ndof_arr, marker='o')
    plt.xlabel("Fixed Gauss Mean [MeV/c²]")
    plt.ylabel(r"$\chi^2/\mathrm{ndof}$")
    plt.title(f"Scan {variable_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/chi2ndof_vs_mean_{variable_name}_s5_n.png")
    plt.close()

    best_mean, best_chi2ndof = min(chi2_ndof_list, key=lambda x: x[1])
    print(f"Bester Fit bei Mean = {best_mean:.1f} MeV, Chi2/ndof = {best_chi2ndof:.3f}")


    return chi2_ndof_list

#------------------------------------------------------------------------

def scan_two_gaussians(keys_pdf, RDS, variable_name, x, output_dir="Run3/Plots_Oc_zerfall1/two_gauss_plots"):
    os.makedirs(output_dir, exist_ok=True)

    # gauss uns sigmas 
    gauss1_means = [2510, 2515, 2520]
    gauss2_means = np.arange(2200, 2515, 15) #sonst wären es zuviele plots geworden 
    sigma_vals = [10, 15]
    x.setRange("fit_range", 2200, 2560)
    cut_expr = f"{variable_name} >= 2200 && {variable_name} <= 2560"
    weighted_data = R.RooDataSet("weighted_set", "set with weights", RDS, RDS.get(), cut_expr, "Nsig_sw")

    # --- Ergebnis speichern ---
    fit_results = {} #dictionary was später gauss und sigmas zugehöriges chi2 und fit zuordnern wird
    chi2_grid = {}

    for sigma1_val in sigma_vals:      #alle kombis mit sigmas und gauss werten 
        for sigma2_val in sigma_vals:
            chi2_matrix = np.zeros((len(gauss1_means), len(gauss2_means))) #später für 2dim heat map

            for i, mean1_val in enumerate(gauss1_means):
                for j, mean2_val in enumerate(gauss2_means):

                    #gauss 1
                    mean1 = R.RooRealVar(f"mean1_{mean1_val}", "mean1", mean1_val)
                    sigma1 = R.RooRealVar(f"sigma1_{sigma1_val}", "sigma1", sigma1_val)
                    mean1.setConstant(True)
                    sigma1.setConstant(True)
                    gauss1 = R.RooGaussian(f"gauss1_{mean1_val}", "Gauss1", x, mean1, sigma1)

                    #gauss 2
                    mean2 = R.RooRealVar(f"mean2_{mean2_val}", "mean2", mean2_val)
                    sigma2 = R.RooRealVar(f"sigma2_{sigma2_val}", "sigma2", sigma2_val)
                    mean2.setConstant(True)
                    sigma2.setConstant(True)
                    gauss2 = R.RooGaussian(f"gauss2_{mean2_val}", "Gauss2", x, mean2, sigma2)

                    #fit parameter 
                    nsig1 = R.RooRealVar(f"nsig1_{mean1_val}", "Yield Gauss1", 0.05, 0.0, 1.0)
                    nsig2 = R.RooRealVar(f"nsig2_{mean2_val}", "Yield Gauss2", 0.05, 0.0, 1.0)

                    # model aus 2 gauss und keys funktion
                    model = R.RooAddPdf(f"model_{mean1_val}_{mean2_val}", "model",R.RooArgList(gauss1, gauss2, keys_pdf),R.RooArgList(nsig1, nsig2))

                    #fit an gewichtete daten
                    result = model.fitTo(weighted_data, R.RooFit.SumW2Error(True), R.RooFit.Save())

                    #plot keys und 2 gauss
                    frame = x.frame(R.RooFit.Title(f"g1={mean1_val}, g2={mean2_val}, s1={sigma1_val}, s2={sigma2_val}"), R.RooFit.Bins(len(bins)-1))
                    weighted_data.plotOn(frame, R.RooFit.DataError(R.RooAbsData.SumW2),R.RooFit.Name("data"))
                    model.plotOn(frame, R.RooFit.LineColor(R.kGray+2), R.RooFit.Name("total_pdf"))
                    model.plotOn(frame, R.RooFit.Components(gauss1.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kRed))
                    model.plotOn(frame, R.RooFit.Components(gauss2.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kBlue))
                    model.plotOn(frame, R.RooFit.Components(keys_pdf.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kGreen+2))

                    #chi2/ndof
                    n_params = int(model.getParameters(weighted_data).selectByAttrib("Constant", False).getSize())
                    chi2ndof = frame.chiSquare("total_pdf", "data", n_params)
                    chi2_matrix[i, j] = chi2ndof #matrix da 2dim (2 gauss)

                    tex = R.TLatex()
                    tex.SetNDC(True)
                    tex.SetTextFont(132)
                    tex.SetTextSize(0.03)
                    tex.DrawLatex(0.15, 0.85, f"#chi^{{2}}/ndof = {chi2ndof:.3f}")
                    frame.addObject(tex)


                    plot_name = f"{variable_name}_g1_{mean1_val}_s{sigma1_val}_g2_{mean2_val}_s{sigma2_val}_n.png"
                    canvas = R.TCanvas(f"canvas_{plot_name}", f"canvas_{plot_name}", 800, 600)
                    frame.Draw()
                    canvas.SaveAs(f"{output_dir}/{plot_name}")
                    canvas.Close()

                    fit_results[(mean1_val, sigma1_val, mean2_val, sigma2_val)] = (result, chi2ndof)  #dictionary was gauss und sigmas fits mit chi2 zuordnet

                    print(f"g1={mean1_val}, s1={sigma1_val} | g2={mean2_val}, s2={sigma2_val} mit chi2/ndof = {chi2ndof:.3f}")
                    result.Print() #später speichern in log dateien

            #2dim chi2 dartellung beider gauss mit heatmap
            plt.figure()
            extent = [gauss2_means[0], gauss2_means[-1], gauss1_means[0], gauss1_means[-1]] #grenzen x und y achse
            plt.imshow(chi2_matrix, extent=extent,origin='lower', aspect='auto')
            plt.colorbar(label=r"$\chi^2/\mathrm{ndof}$")
            plt.xlabel("Gauss2 Mean [MeV/c²]")
            plt.ylabel("Gauss1 Mean [MeV/c²]")
            plt.yticks([2510, 2515, 2520])
            plt.title(f"$\chi^2$/ndof Heatmap: σ1={sigma1_val}, σ2={sigma2_val}")
            plt.tight_layout()
            heatmap_name = f"chi2ndof_heatmap_{variable_name}_s1_{sigma1_val}_s2_{sigma2_val}_n.png"
            plt.savefig(f"{output_dir}/{heatmap_name}")
            plt.close()

            chi2_grid[(sigma1_val, sigma2_val)] = chi2_matrix

    # beste kombi
    best_fit = min(fit_results.items(), key=lambda x: x[1][1])
    (m1, s1, m2, s2), (_, best_chi2ndof) = best_fit
    print("=== Bestes Fit-Ergebnis ===")
    print(f"   Gauss1 mean = {m1} MeV, sigma = {s1}")
    print(f"   Gauss2 mean = {m2} MeV, sigma = {s2}")
    print(f"   chi2/ndof   = {best_chi2ndof:.4f}")
    best_fit[1][0].Print()
#----------------------------------------------------------------------------

def scan_three_gaussians(keys_pdf, RDS, variable_name, x, output_dir="Run3/Plots_Oc_zerfall1/three_gauss_plots"):

    gauss1_means = [2515, 2520]
    gauss2_means = [2470,2475]
    gauss3_means = np.arange(2300, 2450, 10)
    sigma_vals = [5, 10, 15]

    x.setRange("fit_range", 2200, 2560) #negativen sweightpunkt rechts weg
    cut_expr = f"{variable_name} >= 2200 && {variable_name} <= 2560"
    weighted_data = R.RooDataSet("weighted_set", "set with weights", RDS, RDS.get(), cut_expr, "Nsig_sw")

    best_chi2ndof = float("inf")
    best_result = None
    best_model = None
    best_frame = None
    best_combination = None

    for s1 in sigma_vals: #alle möglichen kombis
        for s2 in sigma_vals:
            for s3 in sigma_vals:
                for m1 in gauss1_means:
                    for m2 in gauss2_means:
                        for m3 in gauss3_means:
                            #gauss 1
                            mean1 = R.RooRealVar(f"mean1_{m1}", "mean1", m1)
                            sigma1 = R.RooRealVar(f"sigma1_{s1}", "sigma1", s1)
                            mean1.setConstant(True)
                            sigma1.setConstant(True)
                            gauss1 = R.RooGaussian(f"gauss1_{m1}", "Gauss1", x, mean1, sigma1)

                            #gauss 2
                            mean2 = R.RooRealVar(f"mean2_{m2}", "mean2", m2)
                            sigma2 = R.RooRealVar(f"sigma2_{s2}", "sigma2", s2)
                            mean2.setConstant(True)
                            sigma2.setConstant(True)
                            gauss2 = R.RooGaussian(f"gauss2_{m2}", "Gauss2", x, mean2, sigma2)

                            #gauss 3
                            mean3 = R.RooRealVar(f"mean3_{m3}", "mean3", m3)
                            sigma3 = R.RooRealVar(f"sigma3_{s3}", "sigma3", s3)
                            mean3.setConstant(True)
                            sigma3.setConstant(True)
                            gauss3 = R.RooGaussian(f"gauss3_{m3}", "Gauss3", x, mean3, sigma3)

                            #signal yields
                            nsig1 = R.RooRealVar(f"nsig1_{m1}", "Yield1", 0.03, 0.0, 1.0)
                            nsig2 = R.RooRealVar(f"nsig2_{m2}", "Yield2", 0.03, 0.0, 1.0)
                            nsig3 = R.RooRealVar(f"nsig3_{m3}", "Yield3", 0.03, 0.0, 1.0)

                            #model: 3 Gauss + Keys
                            model = R.RooAddPdf(f"model_{m1}_{m2}_{m3}", "3Gauss + Keys",
                                                R.RooArgList(gauss1, gauss2, gauss3, keys_pdf),
                                                R.RooArgList(nsig1, nsig2, nsig3))

                            result = model.fitTo(weighted_data, R.RooFit.SumW2Error(True), R.RooFit.Save())

                            frame = x.frame(R.RooFit.Title(f"g1={m1}, g2={m2}, g3={m3}, s1={s1}, s2={s2}, s3={s3}"), R.RooFit.Bins(len(bins)-1))
                            weighted_data.plotOn(frame, R.RooFit.DataError(R.RooAbsData.SumW2),R.RooFit.Name("data"))
                            model.plotOn(frame, R.RooFit.LineColor(R.kGray+2),R.RooFit.Name("total_pdf"))
                            model.plotOn(frame, R.RooFit.Components(keys_pdf.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kGreen+2))
                            model.plotOn(frame, R.RooFit.Components(gauss1.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kRed))
                            model.plotOn(frame, R.RooFit.Components(gauss2.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kBlue))
                            model.plotOn(frame, R.RooFit.Components(gauss3.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kMagenta))

                            #chi2/ndof
                            n_params = int(model.getParameters(weighted_data).selectByAttrib("Constant", False).getSize())
                            chi2ndof = frame.chiSquare("total_pdf", "data",n_params)

                            if chi2ndof < best_chi2ndof: #nur plot mit bestem ergebnis zeigen
                                best_chi2ndof = chi2ndof
                                best_result = result
                                best_model = model
                                best_frame = frame
                                best_combination = (m1, s1, m2, s2, m3, s3)

    # Nur besten fit plotten
    if best_frame:
        tex = R.TLatex()
        tex.SetNDC(True)
        tex.SetTextFont(132)
        tex.SetTextSize(0.03)
        tex.DrawLatex(0.15, 0.85, f"#chi^{{2}}/ndof = {best_chi2ndof:.3f}")
        best_frame.addObject(tex)

        canvas = R.TCanvas(f"canvas_best_fit_{variable_name}", f"Best 3-Gauss Fit: {variable_name}", 800, 600)
        best_frame.Draw()
        canvas.SaveAs(f"{output_dir}/best_fit_3gauss_{variable_name}_n.png")
        canvas.Close()

        m1, s1, m2, s2, m3, s3 = best_combination
        print("=== Bester 3-Gauss-Fit ===")
        print(f"Gauss1: mean={m1}, sigma={s1}")
        print(f"Gauss2: mean={m2}, sigma={s2}")
        print(f"Gauss3: mean={m3}, sigma={s3}")
        print(f"chi2/ndof = {best_chi2ndof:.4f}")
        best_result.Print()
    else:
        print("Kein gültiger Fit gefunden.")


#------------------------------------------------------------------------
def scan_three_gaussians_free_fit(keys_pdf, RDS, variable_name, x, output_dir="Run3/Plots_Oc_zerfall1/three_gauss_plots"):

    #fit bereich
    x.setRange("fit_range", 2200, 2560)
    cut_expr = f"{variable_name} >= 2200 && {variable_name} <= 2560"
    weighted_data = R.RooDataSet("weighted_set", "set with weights", RDS, RDS.get(), cut_expr, "Nsig_sw")

    #gauss1
    mean1 = R.RooRealVar("mean1", "Mean 1", 2515, 2505, 2525)
    sigma1 = R.RooRealVar("sigma1", "Sigma 1", 15, 5, 20)
    gauss1 = R.RooGaussian("gauss1", "Gaussian 1", x, mean1, sigma1)

    #gauss2
    mean2 = R.RooRealVar("mean2", "Mean 2", 2470, 2455, 2485)
    sigma2 = R.RooRealVar("sigma2", "Sigma 2", 10, 5, 20)
    gauss2 = R.RooGaussian("gauss2", "Gaussian 2", x, mean2, sigma2)

    #gauss3
    mean3 = R.RooRealVar("mean3", "Mean 3", 2410, 2395, 2425)
    sigma3 = R.RooRealVar("sigma3", "Sigma 3", 15, 5, 20)
    gauss3 = R.RooGaussian("gauss3", "Gaussian 3", x, mean3, sigma3)

    # yields
    nsig1 = R.RooRealVar("nsig1", "Yield Gauss 1", 0.05, 0.0, 1.0)
    nsig2 = R.RooRealVar("nsig2", "Yield Gauss 2", 0.05, 0.0, 1.0)
    nsig3 = R.RooRealVar("nsig3", "Yield Gauss 3", 0.05, 0.0, 1.0)

    #modell: keyspdf + 3 gauss
    model = R.RooAddPdf("model_3gauss_free", "3Gauss + Keys",R.RooArgList(gauss1, gauss2, gauss3, keys_pdf), R.RooArgList(nsig1, nsig2, nsig3))

    #fit
    result = model.fitTo(weighted_data, R.RooFit.SumW2Error(True), R.RooFit.Save())

    #plot
    title_str = f"g1={int(mean1.getVal())}, g2={int(mean2.getVal())}, g3={int(mean3.getVal())}, s1={int(sigma1.getVal())}, s2={int(sigma2.getVal())}, s3={int(sigma3.getVal())}"
    frame = x.frame(R.RooFit.Title(title_str), R.RooFit.Bins(len(bins)-1))
    weighted_data.plotOn(frame, R.RooFit.DataError(R.RooAbsData.SumW2), R.RooFit.Name("data"))
    model.plotOn(frame, R.RooFit.LineColor(R.kGray+2), R.RooFit.Name("total_pdf"))
    model.plotOn(frame, R.RooFit.Components(keys_pdf.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kGreen+2))
    model.plotOn(frame, R.RooFit.Components(gauss1.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kRed))
    model.plotOn(frame, R.RooFit.Components(gauss2.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kBlue))
    model.plotOn(frame, R.RooFit.Components(gauss3.GetName()), R.RooFit.LineStyle(R.kDashed), R.RooFit.LineColor(R.kMagenta))

    #chi2/ndof
    n_params = int(model.getParameters(weighted_data).selectByAttrib("Constant", False).getSize())
    chi2ndof = frame.chiSquare("total_pdf","data",n_params)
    tex = R.TLatex()
    tex.SetNDC(True)
    tex.SetTextFont(132)
    tex.SetTextSize(0.03)
    tex.DrawLatex(0.15, 0.85, f"#chi^{{2}}/ndof = {chi2ndof:.3f}")
    frame.addObject(tex)

    canvas = R.TCanvas("canvas_best_fit_3g_free", "Best 3-Gauss Fit (Free)", 800, 600)
    frame.Draw()
    canvas.SaveAs(f"{output_dir}/best_fit_3gauss_free_{variable_name}_n.png")
    canvas.Close()

    print("=== Ergebnisse des freien 3-Gauss-Fits ===")
    print(f"chi2/ndof = {chi2ndof:.4f}")
    result.Print()

    #pull plot
    pull_hist = frame.pullHist("data", "total_pdf", True)
    pull_frame = x.frame()
    pull_frame.addPlotable(pull_hist, "P")
    pull_frame.SetTitle("Pulls")

    canvas_pull = R.TCanvas("canvas_pull", "Pulls", 800, 300)
    pull_frame.Draw()
    canvas_pull.SaveAs(f"{output_dir}/pull_plot_{variable_name}_n.png")
    canvas_pull.Close()


#-------------------------------------------------------------------------

#funktionen für gleich (M_inv)
def energy(px, py, pz, m):
    return np.sqrt(px**2 + py**2 + pz**2 + m**2)
def total_mass(E, px, py, pz):
    return np.sqrt(E**2 - px**2 - py**2 - pz**2)

roo_var_Oc_M = R.RooRealVar("Oc_M", "Oc_M", mass_min, mass_max)
roo_vars = R.RooArgSet(roo_var_Oc_M, x_var_g, x_var_k)

#für jeden bdt cut auf daten die sweights ermitteln und damit zu shape simulation vergleichen über compare_keys_pdf_to_data
for cut in cut_values:
    df_cut = df_pd[df_pd["BDT"] > cut].copy()

    # M_inv berechnen
    E_Xi = energy(df_cut["Xi_PX"], df_cut["Xi_PY"], df_cut["Xi_PZ"], df_cut["Xi_M"])
    E_K = energy(df_cut["K_PX"], df_cut["K_PY"], df_cut["K_PZ"], K_M)
    E_pi0 = energy(df_cut["pi0_PX"], df_cut["pi0_PY"], df_cut["pi0_PZ"], pi_M)
    E_pi1 = energy(df_cut["pi1_PX"], df_cut["pi1_PY"], df_cut["pi1_PZ"], pi_M)

    PX_1 = df_cut["Xi_PX"] + df_cut["K_PX"] + df_cut["pi0_PX"]
    PY_1 = df_cut["Xi_PY"] + df_cut["K_PY"] + df_cut["pi0_PY"]
    PZ_1 = df_cut["Xi_PZ"] + df_cut["K_PZ"] + df_cut["pi0_PZ"]
    PX_2 = df_cut["Xi_PX"] + df_cut["K_PX"] + df_cut["pi1_PX"]
    PY_2 = df_cut["Xi_PY"] + df_cut["K_PY"] + df_cut["pi1_PY"]
    PZ_2 = df_cut["Xi_PZ"] + df_cut["K_PZ"] + df_cut["pi1_PZ"]

    E_tot_1 = E_Xi + E_K + E_pi0
    E_tot_2 = E_Xi + E_K + E_pi1

    M1 = total_mass(E_tot_1, PX_1, PY_1, PZ_1)
    M2 = total_mass(E_tot_2, PX_2, PY_2, PZ_2)

    df_cut["M_inv_1"] = M1 - df_cut["Xi_M"] + Xi_M
    df_cut["M_inv_2"] = M2 - df_cut["Xi_M"] + Xi_M
    df_cut["M_inv_g"] = df_cut[["M_inv_1", "M_inv_2"]].max(axis=1)
    df_cut["M_inv_k"] = df_cut[["M_inv_1", "M_inv_2"]].min(axis=1)

    # Fit Oc_M für bestimmung sweights
    fit_mask = (df_cut["Oc_M"] > mass_min) & (df_cut["Oc_M"] < mass_max)

    # RooDataSet mit Spalten M_inv k und g
    data_for_rds = {"Oc_M": df_cut.loc[fit_mask, "Oc_M"].values,"M_inv_g": df_cut.loc[fit_mask, "M_inv_g"].values,"M_inv_k": df_cut.loc[fit_mask, "M_inv_k"].values}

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


    #hier wählen was man für modell testen will
    #compare_keys_pdf_to_data(keys_pdf_g, RDS, "M_inv_g", cut,x_var_g)
    #compare_keys_pdf_to_data(keys_pdf_k, RDS, "M_inv_k", cut,x_var_k)

    #gauss_positions(keys_pdf_g_ddl, RDS, "M_inv_g", x_var_g_ddl)
    #gauss_positions(keys_pdf_k_ddl, RDS, "M_inv_k", x_var_k_ddl)

    #scan_two_gaussians(keys_pdf_g_ddl, RDS, "M_inv_g", x_var_g_ddl)
    #scan_three_gaussians(keys_pdf_g_ddl, RDS, "M_inv_g", x_var_g_ddl)
    scan_three_gaussians_free_fit(keys_pdf_g_ddl, RDS, "M_inv_g", x_var_g_ddl)
