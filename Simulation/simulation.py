import ROOT as R
from ROOT import std
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from apd import AnalysisData
from ROOT import RooStats

#R.ROOT.EnableImplicitMT()
R.EnableImplicitMT() 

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

#Filter und BDT cut anwenden um sigma Signal aus Simulation zu erhalten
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

df1_np = pd.DataFrame(df1.AsNumpy(columns=features + ["Omegac_M"]))
df2_np = pd.DataFrame(df2.AsNumpy(columns=features + ["Omegac_M"]))

df_sim_pd = pd.concat([df1_np, df2_np], ignore_index=True)


# df_sim = (df.Filter("Omegac_BKGCAT==20")
#       .Define("pi_Omegac1_nv", "pi_Omegac_1_ProbNNpi * (1 - pi_Omegac_1_ProbNNk)")
#       .Define("pi_Omegac2_nv", "pi_Omegac_2_ProbNNpi * (1 - pi_Omegac_2_ProbNNk)")
#       .Define("K_nv", "K_ProbNNk * (1 - K_ProbNNpi)"))


df_sim_pd["bdt_score"] = bdt.predict_proba(df_sim_pd[features])[:, 1]

#BDT cut definieren
cut= 0.98
df_selected = df_sim_pd[df_sim_pd["bdt_score"] > cut]

#plot fits
fit_variable = "Omegac_M"

# achsentitel
xlabel_root = "#it{m}(#Omega_{c}^{0}) [MeV/#it{c}^{2}]"
xlabel_matplotlib =r"$m(\Omega_c^0)$ [MeV/$c^2$]"

# fit-Bereich
mass = 2695
mass_ranges = (mass-40, mass+40)
mass_min, mass_max = mass_ranges

x_mass = R.RooRealVar(fit_variable, fit_variable, mass_min, mass_max)
rooargset = R.RooArgSet(x_mass)

rdf_cut = R.RDF.FromNumpy({fit_variable: df_selected[fit_variable].values})

helper = R.RooDataSetHelper("data", "data", rooargset)
dataset_helper = rdf_cut.Book(R.std.move(helper), [x_mass.GetName()])
RDS_data = dataset_helper.GetValue()


mean = R.RooRealVar("mean", "mean", 2695, mass_min, mass_max)
sigma = R.RooRealVar("sigma", "sigma", 5, 1, 30)
#gauss = R.RooGaussian("gauss", "gauss", x_mass, mean, sigma)
#CB
a_L = R.RooRealVar('a_L', 'a_L', 1, 0, 20)
n_L = R.RooRealVar('n_L', 'n_L', 1, 0, 20)
a_R = R.RooRealVar('a_R', 'a_R', 1, 0, 20)
n_R = R.RooRealVar('n_R', 'n_R', 1, 0, 20)
CrystalBall=R.RooCrystalBall('CrystalBall','CrystalBall', x_mass ,mean, sigma, a_L, n_L, a_R, n_R)

model = CrystalBall

# fit durchführen
fit_result = model.fitTo(RDS_data, R.RooFit.Save(True))


xframe = x_mass.frame(R.RooFit.Title(f"Signal fit (BDT > {cut:.2f})"), R.RooFit.Bins(50))
RDS_data.plotOn(xframe, R.RooFit.Name("sim_data"))
model.plotOn(xframe, R.RooFit.Name("CB_fit"), R.RooFit.LineColor(R.kRed))
model.paramOn(xframe, R.RooFit.Parameters(R.RooArgSet(mean, sigma, a_L, a_R, n_L, n_R)),
              R.RooFit.Format("NEU", R.RooFit.AutoPrecision(2)), R.RooFit.Layout(0.60, 0.92, 0.88))



xframe.GetXaxis().SetTitle(xlabel_root)
bin_width = (mass_max - mass_min) / 50
xframe.GetYaxis().SetTitle(f"Candidates / ({bin_width:.2f} MeV/#it{{c}}^{{2}})")

c = R.TCanvas(f"fit_canvas_{int(cut*100)}", f"Fit Result BDT > {cut:.2f}", 1600, 1000)
xframe.Draw()

legend = R.TLegend(0.20, 0.75, 0.40, 0.88)
legend.SetTextSize(0.04)
legend.AddEntry("sim_data", "Simulation (Signal)", "p")
legend.AddEntry("CB_fit", "CB Fit", "l")
legend.Draw()



c.SaveAs(f"Simulation/Plots_zerfall1_mix/signal_sigma_fit_bdtcut{int(cut*100)}_CB.png")






'''
#Achtung: ab hier hab ich DDD und DDL irgendwie zusammengefasst aber das war ursprünglich getrennt und ich weiß nicht ob das so geht 
#print(df.GetColumnNames())

#pd
#"Omegac_M",
variable_list1 = ["Omegac_PT","K_PT","pi_Omegac_1_PT","pi_Omegac_2_PT"]
variable_list2 =["Xi_M", "L0_M","Omegac_ENDVERTEX_CHI2"]
variable_list3 =["pi_Omegac_1_IPCHI2_OWNPV", "pi_Omegac_2_IPCHI2_OWNPV","Omegac_FDCHI2_OWNPV"]
variable_list4 = ["Xi_FDCHI2_OWNPV","Omegac_DIRA_OWNPV","K_IPCHI2_OWNPV"]
variable_list5 = ["pi_Omegac1_nv","pi_Omegac2_nv","K_nv"]
#variable_list6= ["pi_Omegac_1_ProbNNpi","pi_Omegac_1_ProbNNk","pi_Omegac_2_ProbNNpi","pi_Omegac_2_ProbNNk"]
#variable_list7 =["K_ProbNNk","K_ProbNNpi"]
variable_list6 = ["Omegac_FD_OWNPV","Xi_FD_OWNPV","pi_Omegac_1_IP_OWNPV","K_IP_OWNPV"]

pd_data     = pd.DataFrame(df_sim.AsNumpy(columns=variable_list6))
print('pd ausgeführt')


# background aus Run2 
datasets = AnalysisData("charm", "hyperon_spectroscopy")


root_files_17_d = datasets(name="data_xipikpi_17_magdown_job")
root_files_18_d = datasets(name="data_xipikpi_18_magdown_job")
root_files_16_d = datasets(name="data_xipikpi_16_magdown_job")
root_files_17_u = datasets(name="data_xipikpi_17_magup_job")
root_files_18_u = datasets(name="data_xipikpi_18_magup_job")
root_files_16_u = datasets(name="data_xipikpi_16_magup_job")
root_files = root_files_17_d+root_files_18_d+root_files_16_d+root_files_17_u+root_files_18_u+root_files_16_u

print('len_files (gesamt):', len(root_files))
tree_name3 = f'TupleOmegac2XiPiKPi_DDL/DecayTree'
tree_name4 = f'TupleOmegac2XiPiKPi_DDD/DecayTree'
df3 = R.ROOT.RDataFrame(tree_name3, root_files)
df4 = R.ROOT.RDataFrame(tree_name4, root_files)
df_data = df3 +df4

df_back = (df_data
        .Define("pi_Omegac1_nv", "pi_Omegac_1_ProbNNpi * (1 - pi_Omegac_1_ProbNNk)")
        .Define("pi_Omegac2_nv", "pi_Omegac_2_ProbNNpi * (1 - pi_Omegac_2_ProbNNk)")
        .Define("K_nv", "K_ProbNNk * (1 - K_ProbNNpi)"))

mean_Oc  = 2695.5 #das hier bei DDL/DDD unterscheiden , DDL: 2695.6 DDD: 2695.5
sigma_Oc = 5.97 #DDL: 5.34 DDD: 5.97
cut_low  = mean_Oc - 3*sigma_Oc
cut_high = mean_Oc + 3*sigma_Oc


cuts = f"(Omegac_M < {cut_low}) || (Omegac_M > {cut_high})"
df_back_cut = df_back.Filter(cuts)
pd_back_cut = pd.DataFrame(df_back_cut.AsNumpy(columns=variable_list6))

# x_mass = R.RooRealVar("Omegac_M", "Omegac_M", cut_low-50, cut_high+50)
# x_pt   = R.RooRealVar("Omegac_PT", "Omegac_PT", 0, 1e6)

# helper = R.RooDataSetHelper("data", "data", R.RooArgSet(x_mass, x_pt))
# dataset_helper = df_back_cut.Book(R.std.move(helper),[x_mass.GetName(), x_pt.GetName()])
# RDS_back = dataset_helper.GetValue()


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
    return min_interval

label_map = {
    "pi_Omegac1_nv": "pi_Omegac_1_ProbNNpi * (1 - pi_Omegac_1_ProbNNk)",
    "pi_Omegac2_nv": "pi_Omegac_2_ProbNNpi * (1 - pi_Omegac_2_ProbNNk)",
    "K_nv":          "K_ProbNNk * (1 - K_ProbNNpi)"}


def compare_two_distributions_plot(data_1, data_2, variable, output_location):

    os.makedirs(output_location, exist_ok=True)
    np_1 = data_1[variable].dropna()
    np_2 = data_2[variable].dropna()

    range_1 = interval(np_1,0.95)
    range_2 = interval(np_2,0.95)
    lower = min(range_1[0], range_2[0])
    upper = max(range_1[1], range_2[1])

    first_label = "bkg, data"
    second_label = "sig, sim"
    output_name = "sig_vs_bkg"

    plt.hist(np_1, range=(lower, upper), bins=50, histtype="step", label=first_label, density=True)
    plt.hist(np_2, range=(lower, upper), bins=50, histtype="step", label=second_label, density=True)
    #plt.xlabel(variable)
    pretty_label = label_map.get(variable, variable) #
    plt.xlabel(pretty_label) #
    plt.ylabel("Candidates / (a. u.)")
    plt.legend(loc="best")
    plt.tight_layout()
    #plt.savefig(f"{output_location}/{output_name}_{variable}.pdf")
    plt.savefig(f"{output_location}/{output_name}_{variable}.png")
    plt.close()


# for var in variable_list6:
#     if var in pd_data.columns and var in pd_back_cut.columns:
#         compare_two_distributions_plot(data_1=pd_back_cut,data_2=pd_data,variable=var,output_location=f"Simulation/Plots_zerfall1_{track2}")
'''

