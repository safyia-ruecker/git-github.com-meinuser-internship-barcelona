
import pandas as pd
import uproot
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve
from xgboost import XGBClassifier

import ROOT as R
from ROOT import std
import argparse
import os
from apd import AnalysisData
from ROOT import RooStats
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from scipy.stats import ks_2samp

import ROOT as R
import numpy as np
import pandas as pd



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


#simulation data 
sim_files = ["/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_17MagUp.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagDown.root",
    "/afs/cern.ch/user/l/lcalefic/work/public/Omegac2XiPiKPi_simulation_18MagUp.root"]

tree_name= f"TupleOmegac2XiPiKPi_{track2}/DecayTree"

df = R.ROOT.RDataFrame(tree_name, sim_files)
df_sim = (df.Filter("Omegac_BKGCAT==20"))
# Vor Filter
n_1 = df_sim.Count().GetValue()
print("Anzahl Signal-Daten vor Filter:", n_1)

df_sim = df_sim.Filter('abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000')\
    .Filter('K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000')\
    .Filter('Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9')\
    .Filter('K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1')\
    .Filter('Omegac_DIRA_OWNPV > 0.9995')\
    .Filter('pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025')\
    .Filter('pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7')\
    .Filter('K_ProbNNk > 0.6 && K_ProbNNpi < 0.3')\
    .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10')

#lockerere Filter (c)
# .Filter('abs(Omegac_M - 2695) < 70')\
#     .Filter('Omegac_PT > 1500 && K_PT > 250 && pi_Omegac_1_PT > 125 && pi_Omegac_2_PT > 125')\
#     .Filter('abs(Xi_M - 1321) < 20 && abs(L0_M - 1115) < 20 && Omegac_ENDVERTEX_CHI2 < 35')\
#     .Filter(' pi_Omegac_1_ProbNNpi*(1 - pi_Omegac_1_ProbNNk) > 0.2 && pi_Omegac_2_ProbNNpi*(1 - pi_Omegac_2_ProbNNk) > 0.2')\
#     .Filter('K_ProbNNk*(1 - K_ProbNNpi) > 0.2 && Omegac_DIRA_OWNPV > 0.9995')


# Filter aus BA mit manchen Änderungen (c2)
# .Filter('abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000')\
#     .Filter('K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000')\
#     .Filter('Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9')\
#     .Filter('K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1')\
#     .Filter('Omegac_DIRA_OWNPV > 0.9995')\
#     .Filter('pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025')\
#     .Filter('pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7')\
#     .Filter('K_ProbNNk > 0.6 && K_ProbNNpi < 0.3')\
#     .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10')



# Nach Filter
n_2 = df_sim.Count().GetValue()
print("Anzahl Signal-Daten nach Filter:", n_2)

name = f"{track2}"

# alte variablen liste
# variable_list0 =["Xi_M", "L0_M","Omegac_ENDVERTEX_CHI2","pi_Omegac_1_IPCHI2_OWNPV", "pi_Omegac_2_IPCHI2_OWNPV",
# "Omegac_FDCHI2_OWNPV","Xi_FDCHI2_OWNPV","Omegac_DIRA_OWNPV","K_IPCHI2_OWNPV","pi_Omegac1_nv","pi_Omegac2_nv","K_nv"]


#liste mit mehr variablen
variable_list0 = ["Omegac_ENDVERTEX_CHI2","pi_Omegac_1_IPCHI2_OWNPV", "pi_Omegac_2_IPCHI2_OWNPV",
"Omegac_FDCHI2_OWNPV","Xi_FDCHI2_OWNPV","Omegac_DIRA_OWNPV","K_IPCHI2_OWNPV", #bis hierhin waren alles alte variablen
"K_ProbNNk","K_ProbNNpi","pi_Omegac_1_ProbNNk","pi_Omegac_2_ProbNNk","pi_Omegac_1_ProbNNpi",   #Probs
"pi_Omegac_2_ProbNNpi","pi_Omegac_1_TRACK_GhostProb","pi_Omegac_2_TRACK_GhostProb","K_TRACK_GhostProb", #Probs
"K_PIDK","pi_Omegac_1_PIDK","pi_Omegac_2_PIDK","L0_FDCHI2_OWNPV","Omegac_IP_OWNPV","Omegac_IPCHI2_OWNPV", #u.a. PIDs
"pi_Xi_IPCHI2_OWNPV","pi_Xi_ProbNNk","pi_Xi_ProbNNpi","pi_Xi_PIDK", #pi_Xi
"pi_IPCHI2_OWNPV","pi_ProbNNk","pi_ProbNNpi","pi_PIDK"] #pi_L0


# background aus Run2 
datasets = AnalysisData("charm", "hyperon_spectroscopy")

if decay == '1':
    root_files = datasets(name="data_xipikpi_17_magdown_job")

    print('len_files (gesamt):', len(root_files))
    tree_name2 = f'TupleOmegac2XiPiKPi_{track2}/DecayTree'


df_back = (R.ROOT.RDataFrame(tree_name2, root_files))
df_back = df_back.Filter('abs(Omegac_M - 2695) < 100 && Omegac_PT > 2000')\
    .Filter('K_PT > 400 && pi_Omegac_1_PT > 250 && pi_Omegac_2_PT > 250 && Xi_PT > 1000')\
    .Filter('Omegac_ENDVERTEX_CHI2 < 20 && Omegac_IP_OWNPV < 0.1 && Omegac_IPCHI2_OWNPV < 9')\
    .Filter('K_IPCHI2_OWNPV > 1 && pi_Omegac_1_IPCHI2_OWNPV > 1 && pi_Omegac_2_IPCHI2_OWNPV > 1')\
    .Filter('Omegac_DIRA_OWNPV > 0.9995')\
    .Filter('pi_Omegac_1_ProbNNk < 0.025 && pi_Omegac_2_ProbNNk < 0.025')\
    .Filter('pi_Omegac_1_ProbNNpi > 0.7 && pi_Omegac_2_ProbNNpi > 0.7')\
    .Filter('K_ProbNNk > 0.6 && K_ProbNNpi < 0.3')\
    .Filter('abs(Xi_M - 1321) < 15 && abs(L0_M - 1115) < 10')


mean_Oc  = 2695.6 #das hier bei DDL/DDD unterscheiden , DDL: 2695.6 DDD: 2695.5
sigma_Oc = 5.34 #DDL: 5.34 DDD: 5.97
cut_low  = mean_Oc - 3*sigma_Oc
cut_high = mean_Oc + 3*sigma_Oc


cuts = f"(Omegac_M < {cut_low}) || (Omegac_M > {cut_high})"
df_bkg = df_back.Filter(cuts).Range(n_2)

print('df ausgeführt')

training_columns =  variable_list0

df_sim_pd = pd.DataFrame(df_sim.AsNumpy(training_columns))
df_bkg_pd = pd.DataFrame(df_bkg.AsNumpy(training_columns))

n_sim = df_sim.Count().GetValue()
n_bkg = df_bkg.Count().GetValue()

print(f"Anzahl Daten Simulation: {n_sim}")
print(f"Anzahl Daten background: {n_bkg}")

print("pd ausgeführt")

df_sim_pd["category"] = 1
df_bkg_pd["category"] = 0

#-------- Korrelationsplots für signal und bkg --------
import seaborn as sns

def plot_corr(df, features, path, title):
    corr = df[features].corr()
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

out_dir=f"Simulation/Plots_zerfall{decay}_{track2}"
plot_corr(df_sim_pd, variable_list0, f"{out_dir}/correlation_signal.png", "Korrelation Signal")
plot_corr(df_bkg_pd, variable_list0, f"{out_dir}/correlation_background.png", "Korrelation Background")


#----------------------------------

# Now merge the data together
BDT_data = pd.concat([df_bkg_pd, df_sim_pd], copy=True, ignore_index=True)
training_data, test_data = train_test_split(BDT_data, test_size=0.2, random_state=3142)

print('Trainingsdaten zusammengeführt')


#vergleich BDT Wert (W. Signal) für Daten aus Simulation und bkg
#plot_comparision('BDT', df_sim_pd, df_bkg_pd)

from sklearn.metrics import roc_curve, auc

def bdt_performance(model, df, features):
    y_true = df["category"]
    y_score = model.predict_proba(df[features])[:, 1]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_score = auc(fpr, tpr)
    return auc_score, fpr, tpr

def make_feature_selection(training_data, test_data, training_variables, name, hyper_params={}):
    import matplotlib.pyplot as plt
    import pandas as pd

    auc_test_scores = []
    auc_train_scores = []
    dropped_features = []

    features = training_variables.copy()
    number_of_initial_features = len(features)
    print("Number of initial features: ", number_of_initial_features)

    for i in range(number_of_initial_features-1):
        bdt = XGBClassifier(**hyper_params)
        print(f"- Step {i}: training BDT with features: ", features)
        bdt.fit(training_data[features], training_data["category"])

        auc_train, fpr_train, tpr_train = bdt_performance(bdt, training_data, features)
        auc_test, fpr_test, tpr_test = bdt_performance(bdt, test_data, features)

        feature_importance = pd.Series(bdt.feature_importances_, index=features)
        sorted_fi = feature_importance.sort_values(ascending=False)
        sorted_fi_np = sorted_fi.to_numpy()
        sorted_keys = sorted_fi.keys()

        if i==0:
            best_bdt = bdt
            best_auc_test = auc_test
            training_columns = features.copy()
        elif auc_test > 0.995*best_auc_test:
            best_bdt = bdt
            best_auc_test = auc_test
            best_bdt_i = i
            training_columns = features.copy()

        dropped_features.append(sorted_keys[-1])
        features.remove(sorted_keys[-1])
        auc_test_scores.append(auc_test)
        auc_train_scores.append(auc_train)

    plt.plot([i for i in range(len(auc_test_scores))], auc_test_scores[::-1], "C0-", label="AUC test of each BDT")
    plt.plot([i for i in range(len(auc_train_scores))], auc_train_scores[::-1], "C1-", label="AUC train of each BDT")
    plt.axvline(x=number_of_initial_features-best_bdt_i, color="C2", label="cut for selected features")
    plt.ylabel("AUC")
    plt.xlabel("Number of training variables")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f"{name}_feature_selection_c2_n.pdf")
    plt.clf()

    return (best_bdt, training_columns)



#------ cross validation mit feature selection und hyperparameteroptimierung für jeden fold -----------
kf = KFold(n_splits=5, shuffle=True, random_state=1) #splittet daten zufällig in 5 teile 

X = BDT_data[variable_list0]
y = BDT_data["category"].values

best_auc = -1
fold_idx = 0

auc_fs_list = []
fpr_fs_list = []
tpr_fs_list = []

auc_opt_list = []
fpr_opt_list = []
tpr_opt_list = []

ks_sig_list = []
ks_bkg_list = []


for train_index, test_index in kf.split(X):  #kf.split liefert Indizes Spalten welche zu test und trainingsdaten gehören
    fold_idx += 1
    print(f"=== Fold {fold_idx} ===")

    X_train, X_test = X.iloc[train_index], X.iloc[test_index] #gibt mir jeweils trainings/test feature spalteneinträge
    y_train, y_test = y[train_index], y[test_index] #category 0/1 auf trainings/test data 

    train_data = X_train.copy()
    train_data["category"] = y_train
    test_data = X_test.copy()
    test_data["category"] = y_test #wieder dataframes von jeweils trainings und test data mit catergories

    # feature selection in jedem fold mit anfangsparametern
    bdt_selected_fold, selected_features_fold = make_feature_selection(train_data, test_data, variable_list0,
        f"{out_dir}/bdt_fold{fold_idx}",hyper_params={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3})

    # --------roc nach feature selection--------
    auc_fs, fpr_fs, tpr_fs = bdt_performance(bdt_selected_fold, test_data, selected_features_fold)
    auc_fs_list.append(auc_fs)
    fpr_fs_list.append(fpr_fs)
    tpr_fs_list.append(tpr_fs)

    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
    plt.plot(fpr_fs, tpr_fs, label=f"Fold {fold_idx} (AUC = {auc_fs:.3f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (Fold {fold_idx}) – After Feature Selection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_fold{fold_idx}_after_fs.png")
    plt.close()


    # parameteroptimierung auf ausgewählten features
    bdt = xgb.XGBClassifier()  

    param_grid = {'n_estimators': [100, 200, 300, 400],'learning_rate': [0.5, 0.1, 0.15, 0.2, 0.25],'max_depth': [2, 3, 4, 5]}

    grid_search = GridSearchCV(bdt,param_grid,cv=5,scoring="f1")

    print("Start Parameteroptimierung")
    grid_search.fit(train_data[selected_features_fold], train_data['category'])
    print("Ende Parameteroptimierung")
    fold_best_params = grid_search.best_params_


    # bester BDT für jeweiligen fold (mit feature selection und parameter optimierung)
    bdt_fold = grid_search.best_estimator_

    auc_opt, fpr_opt, tpr_opt = bdt_performance(bdt_fold, test_data, selected_features_fold)
    auc_opt_list.append(auc_opt)
    fpr_opt_list.append(fpr_opt)
    tpr_opt_list.append(tpr_opt)

    # BDT werte als spalte anhängen
    train_data["BDT"] = bdt_fold.predict_proba(train_data[selected_features_fold])[:, 1]
    test_data["BDT"] = bdt_fold.predict_proba(test_data[selected_features_fold])[:, 1]

    # ks test zwischen train und test verteilungen
    ks_bkg = ks_2samp(train_data.query("category==0")['BDT'], test_data.query("category==0")['BDT'])[0]
    ks_sig = ks_2samp(train_data.query("category==1")['BDT'], test_data.query("category==1")['BDT'])[0]

    ks_sig_list.append(ks_sig)
    ks_bkg_list.append(ks_bkg)

    #------------------ BDT output plot -------------------
    plt.figure()
    bins = np.linspace(0, 1, 50)

    # signal
    plt.hist(test_data.query("category==1")["BDT"], bins=bins, histtype="stepfilled", density=True,
            label="Signal (test)", color='orange', alpha=0.35)
    plt.hist(train_data.query("category==1")["BDT"], bins=bins, histtype="step", density=True,
            label="Signal (train)", color='orange', linewidth=1.4)

    # bkg
    plt.hist(test_data.query("category==0")["BDT"], bins=bins, histtype="stepfilled", density=True,
            label="Bkg (test)", color='lightblue', alpha=0.35)
    plt.hist(train_data.query("category==0")["BDT"], bins=bins, histtype="step", density=True,
            label="Bkg (train)", color='lightblue', linewidth=1.4)

    plt.xlabel("BDT score")
    plt.ylabel("Normalized events")
    plt.yscale("log")
    plt.title(f"BDT Fold {fold_idx} – KS: sig={ks_sig:.5f}, bkg={ks_bkg:.5f}")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/bdt_output_fold{fold_idx}.png")
    plt.close()


    # ------roc curve plot nach Parameteroptimierung---------------
    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
    plt.plot(fpr_opt, tpr_opt, label=f"Fold {fold_idx} (AUC = {auc_opt:.3f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (Fold {fold_idx}) – After Parameter Optimization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_fold{fold_idx}_after_po.png")
    plt.close()


    auc_score_val = auc_opt
    print(f"AUC Fold {fold_idx} (nach FS + Opt): {auc_score_val:.4f}")

    # bdt von bestem auc aller folds nach feature sel. und params.opt. wählen
    if auc_score_val > best_auc:
        best_auc = auc_score_val
        best_bdt = bdt_fold
        best_features = selected_features_fold
        best_train_data = train_data
        best_test_data = test_data
        best_fold_idx = fold_idx

print("AUCs nach Feature Selection pro fold:")
for i, auc_val in enumerate(auc_fs_list, 1):
    print(f"  Fold {i}: AUC = {auc_val:.4f}")

print("AUCs nach Parameteroptimierung pro fold:")
for i, auc_val in enumerate(auc_opt_list, 1):
    print(f"  Fold {i}: AUC = {auc_val:.4f}")

print("KS-Werte (sig) pro fold:")
for i, ks_val in enumerate(ks_sig_list, 1):
    print(f"  Fold {i}: KS (Signal) = {ks_val:.5f}")

print("KS-Werte (bkg) pro fold:")
for i, ks_val in enumerate(ks_bkg_list, 1):
    print(f"  Fold {i}: KS (Bkg) = {ks_val:.5f}")


#gemeinsamer plot roc curve nach fs
plt.figure()
for i in range(5):
    plt.plot(fpr_fs_list[i], tpr_fs_list[i], label=f"Fold {i+1} (AUC = {auc_fs_list[i]:.3f})")

plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves – After Feature Selection")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(f"{out_dir}/roc_all_folds_after_fs.png")
plt.close()

plt.figure()
for i in range(5):
    plt.plot(fpr_opt_list[i], tpr_opt_list[i], label=f"Fold {i+1} (AUC = {auc_opt_list[i]:.3f})")
plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves – After Parameter Optimization")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(f"{out_dir}/roc_all_folds_after_po.png")
plt.close()



print(f"\nBest AUC: {best_auc:.4f} (Fold {best_fold_idx})")
print(f"Selected features: {best_features}")
print(f"Best parameters: {best_bdt.get_params()}")



# bdt und features speichern
import joblib
model_save_path = f"{out_dir}/best_bdt.model"
features_save_path = f"{out_dir}/selected_features.joblib"
joblib.dump(best_bdt, model_save_path)
joblib.dump(best_features, features_save_path)

# bdt werte als spalte
for df in [df_sim_pd, df_bkg_pd, best_train_data, best_test_data]:
    df["BDT"] = best_bdt.predict_proba(df[best_features])[:, 1]



# anzahl events signal und bkg nach cut BDT
# den ersten eintrag (threshold = inf) überspringen damit später maximum bestimmbar

# -------- feature importance plot -----------------
importances = best_bdt.feature_importances_
features = np.array(best_features)

# sortieren
indices = np.argsort(importances)
sorted_features = features[indices]
sorted_importances = importances[indices]

# plot
plt.figure(figsize=(8, max(4, len(features) * 0.3)))
plt.barh(sorted_features, sorted_importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Feature Importance (best BDT)")
plt.tight_layout()
plt.savefig(f"{out_dir}/bdt_feature_importance_cv2_n.png")
plt.close()

#-----------------------


# fpr        = fpr[1:]
# tpr        = tpr[1:]
# thresholds = thresholds[1:]

# S = n_sim*tpr
# B = n_bkg*fpr
# metric = S/np.sqrt(S+B)

# plt.figure()
# plt.plot(thresholds, metric)
# plt.xlabel('BDT cut value')
# plt.ylabel('$\\frac{S}{\\sqrt{S+B}}$')
# plt.xlim(0, 1.0)
# plt.savefig(f"Simulation/Plots_zerfall{decay}_{track2}/bdt_S_B.png")



# optimal_index = np.argmax(metric) #maximum dieses wertes ist stelle wo bester cut
# optimal_metric = metric[optimal_index] #maximalwert
# optimal_cut = thresholds[optimal_index] #cutstelle
# print(f'The optimal cut value is {optimal_cut:.2f} with and S/sqrt(S+B) of {optimal_metric:.2f}')



# #------------ auf daten mit signal und hintergrund anwenden (Run2 35 files) ------------
df_data = df_back

df_data_pd = pd.DataFrame(df_data.AsNumpy(best_features + ["Omegac_M"]))




# p2 = bdt.predict_proba(df_data_pd[training_columns].head())
# print(p2)

df_data_pd['BDT'] = best_bdt.predict_proba(df_data_pd[best_features])[:,1] #neue spalte mit BDT Wert (W. Signal)
print('W. Signal in Daten:',df_data_pd['BDT'][:8])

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

    #ohne bdt cut
    plt.figure()
    plt.hist(data_all, bins=bins_all, histtype="step", color="black")
    plt.xlabel(f"{particle} {unit}")
    plt.ylabel("Häufigkeit")
    plt.title(f"{particle} ohne BDT-Cut")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{particle}_no_bdtcut_2.png")
    plt.close()

    #mit bdt cut
    plt.figure()
    plt.hist(data_cut, bins=bins_cut, histtype="step", color="blue")
    plt.xlabel(f"{particle} {unit}")
    plt.ylabel("Häufigkeit")
    plt.title(f"{particle} mit BDT > {cut}")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{particle}_cut_{name2}_cv_2.png")
    plt.close()

hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.98, f"Simulation/Plots_zerfall{decay}_{track2}","98")
hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.95, f"Simulation/Plots_zerfall{decay}_{track2}","95")
hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.80, f"Simulation/Plots_zerfall{decay}_{track2}","80")
hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.70, f"Simulation/Plots_zerfall{decay}_{track2}","70")
hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.60, f"Simulation/Plots_zerfall{decay}_{track2}","60")
hists(df_data_pd, 'Omegac_M', '[MeV/$c^2$]', 0.50, f"Simulation/Plots_zerfall{decay}_{track2}","50")

