
import ROOT as R
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


#------------- Zefalldatei 1 (Xi)---------------------------------

# df1 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_DDL/DecayTree', '/eos/user/s/sruecker/00229336_00000001_1.hyperons.root')
# df2 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_LLL/DecayTree', '/eos/user/s/sruecker/00229336_00000001_1.hyperons.root')
# df3 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_DDD/DecayTree', '/eos/user/s/sruecker/00229336_00000001_1.hyperons.root').Filter("pi_Xi_PIDK < 5")

# variablen=['Omegac_P','Xi_P','L0_P','pi_Xi_P','pi_Omegac_1_P','pi_Omegac_2_P','K_P','pr_P','pi_P', 
# 'Omegac_PT','Xi_PT','L0_PT','pi_Xi_PT','pi_Omegac_1_PT','pi_Omegac_2_PT','K_PT','pr_PT','pi_PT', 
# 'Omegac_IPCHI2_OWNPV','Xi_IPCHI2_OWNPV','L0_IPCHI2_OWNPV','pi_Xi_IPCHI2_OWNPV','pi_Omegac_1_IPCHI2_OWNPV','pi_Omegac_2_IPCHI2_OWNPV','K_IPCHI2_OWNPV','pr_IPCHI2_OWNPV','pi_IPCHI2_OWNPV', 
# 'Omegac_IP_OWNPV','Xi_IP_OWNPV','L0_IP_OWNPV','pi_Xi_IP_OWNPV','pi_Omegac_1_IP_OWNPV','pi_Omegac_2_IP_OWNPV','K_IP_OWNPV','pr_IP_OWNPV','pi_IP_OWNPV', 
# 'pi_Xi_TRACK_CHI2NDOF','pi_Omegac_1_TRACK_CHI2NDOF','pi_Omegac_2_TRACK_CHI2NDOF','K_TRACK_CHI2NDOF','pr_TRACK_CHI2NDOF', 'pi_TRACK_CHI2NDOF',
# 'pi_Xi_ProbNNk','pi_Omegac_1_ProbNNk','pi_Omegac_2_ProbNNk','K_ProbNNk','pr_ProbNNk','pi_ProbNNk', 
# 'pi_Xi_ProbNNp','pi_Omegac_1_ProbNNp','pi_Omegac_2_ProbNNp','K_ProbNNp','pr_ProbNNp', 'pi_ProbNNp',
# 'pi_Xi_PIDK','pi_Omegac_1_PIDK','pi_Omegac_2_PIDK','K_PIDK','pr_PIDK', 'pi_PIDK',
# 'pi_Xi_PIDp','pi_Omegac_1_PIDp','pi_Omegac_2_PIDp','K_PIDp','pr_PIDp', 'pi_PIDp',
# 'pi_Xi_ProbNNpi','pi_Omegac_1_ProbNNpi','pi_Omegac_2_ProbNNpi','K_ProbNNpi','pr_ProbNNpi', 'pi_ProbNNpi',
# 'Omegac_FD_OWNPV','Xi_FD_OWNPV','L0_FD_OWNPV', 
# 'Omegac_FDCHI2_OWNPV','Xi_FDCHI2_OWNPV','L0_FDCHI2_OWNPV', 
# 'Omegac_ENDVERTEX_CHI2','Xi_ENDVERTEX_CHI2','L0_ENDVERTEX_CHI2'] 


# #------------- Zefalldatei 2 (Omega)---------------------------------
df1 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_DDL/DecayTree', '/eos/user/s/sruecker/00229334_00000004_1.hyperons.root')
df2 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_LLL/DecayTree', '/eos/user/s/sruecker/00229334_00000004_1.hyperons.root')
df3 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_DDD/DecayTree', '/eos/user/s/sruecker/00229334_00000004_1.hyperons.root').Filter("K_PIDK > 5")

#print(df1.GetColumnNames())


variablen=['Omegac_P','Omega_P','L0_P','pi_Omegac_1_P','pi_Omegac_2_P','K_P','pr_P','pi_P','pi_mi_Omegac_P', 
'Omegac_PT','Omega_PT','L0_PT','pi_Omegac_1_PT','pi_Omegac_2_PT','K_PT','pr_PT','pi_PT','pi_mi_Omegac_PT', 
'Omegac_IPCHI2_OWNPV','Omega_IPCHI2_OWNPV','L0_IPCHI2_OWNPV','pi_Omegac_1_IPCHI2_OWNPV','pi_Omegac_2_IPCHI2_OWNPV','K_IPCHI2_OWNPV','pr_IPCHI2_OWNPV','pi_IPCHI2_OWNPV','pi_mi_Omegac_IPCHI2_OWNPV', 
'Omegac_IP_OWNPV','Omega_IP_OWNPV','L0_IP_OWNPV','pi_Omegac_1_IP_OWNPV','pi_Omegac_2_IP_OWNPV','K_IP_OWNPV','pr_IP_OWNPV','pi_IP_OWNPV', 'pi_mi_Omegac_IP_OWNPV',
'pi_Omegac_1_TRACK_CHI2NDOF','pi_Omegac_2_TRACK_CHI2NDOF','K_TRACK_CHI2NDOF','pr_TRACK_CHI2NDOF', 'pi_TRACK_CHI2NDOF','pi_mi_Omegac_TRACK_CHI2NDOF',
'pi_Omegac_1_ProbNNk','pi_Omegac_2_ProbNNk','K_ProbNNk','pr_ProbNNk','pi_ProbNNk','pi_mi_Omegac_ProbNNk', 
'pi_Omegac_1_ProbNNp','pi_Omegac_2_ProbNNp','K_ProbNNp','pr_ProbNNp', 'pi_ProbNNp','pi_mi_Omegac_ProbNNp',
'pi_Omegac_1_PIDK','pi_Omegac_2_PIDK','K_PIDK','pr_PIDK', 'pi_PIDK','pi_mi_Omegac_PIDK',
'pi_Omegac_1_PIDp','pi_Omegac_2_PIDp','K_PIDp','pr_PIDp', 'pi_PIDp','pi_mi_Omegac_PIDp',
'pi_Omegac_1_ProbNNpi','pi_Omegac_2_ProbNNpi','K_ProbNNpi','pr_ProbNNpi', 'pi_ProbNNpi','pi_mi_Omegac_ProbNNpi',
'Omegac_FD_OWNPV','Omega_FD_OWNPV','L0_FD_OWNPV', 
'Omegac_FDCHI2_OWNPV','Omega_FDCHI2_OWNPV','L0_FDCHI2_OWNPV', 
'Omegac_ENDVERTEX_CHI2','Omega_ENDVERTEX_CHI2','L0_ENDVERTEX_CHI2'] 


pd1 = pd.DataFrame(df1.AsNumpy(columns=variablen))
pd2 = pd.DataFrame(df2.AsNumpy(columns=variablen)) 
pd3 = pd.DataFrame(df3.AsNumpy(columns=variablen)) 


#--------------95%Verteilungsintervall--------------------------------------------------

def interval(data,percent):
    n=int(len(data))
    sorted_data=np.sort(data)

    k=int(percent*n) #anzahl datenpunkte im intervall


    min_breite= np.inf #oo als Startwert
    min_interval=(None,None) #ertsmal auf nichts setzen als Start
    #Schleife bauen um iterationsweise von 1 bis 95.000 wert intervall zu betrachten usw

    for i in range(n-k+1):  #da i von 0 bis n-k iteriert (Verschiebung Intervallfenster)
        l=sorted_data[i]          
        r=sorted_data[i+k-1]    #da man bei 0 anfängt mit 1.wert ist endwert k-1 in fenster
        breite= r-l

        if breite< min_breite:
            min_breite=breite
            min_interval=(l,r)

    return min_breite, min_interval

#------------------hists-----------------------------------------
nbin=50

def hists(particle, unit):
    par = particle
    data1 = pd1[par]
    data2 = pd2[par]
    data3 = pd3[par]

    b1, (l1, r1) = interval(data1, 0.95)
    b2, (l2, r2) = interval(data2, 0.95)
    b3, (l3, r3) = interval(data3, 0.95) 
    l = min(l1, l2, l3)
    r = max(r1, r2, r3)

    bins = np.linspace(l, r, nbin + 1)

    # Plot
    plt.figure()
    plt.hist(data1, bins=bins, label='DDL', color='green', histtype='step')
    plt.hist(data2, bins=bins, label='LLL', color='red', histtype='step')
    plt.hist(data3, bins=bins, label='DDD', color='blue', histtype='step')
    plt.xlabel(f'{particle} {unit}')
    plt.ylabel('Häufigkeit')
    plt.legend()
    plt.tight_layout()
    #plt.savefig(f'Plots_var_zerfall2/{particle}.pdf')
    plt.savefig(f'Plots_variablen_vgl/{particle}.pdf')
    plt.close()


# #P
# print(hists('Omegac_P','[MeV/$c$]'))
# #print(hists('Omega_P','[MeV/$c$]'))
# print(hists('Xi_P','[MeV/$c$]'))
# print(hists('L0_P','[MeV/$c$]'))
# print(hists('pi_Omegac_1_P','[MeV/$c$]'))
# print(hists('pi_Omegac_2_P','[MeV/$c$]'))
# print(hists('pi_P','[MeV/$c$]'))
# #print(hists('pi_mi_Omegac_P','[MeV/$c$]'))
# print(hists('K_P','[MeV/$c$]'))
# print(hists('pr_P','[MeV/$c$]'))

# #P_T
# print(hists('Omegac_PT','[MeV/$c$]'))
# # print(hists('Omega_PT','[MeV/$c$]'))
# print(hists('Xi_PT','[MeV/$c$]'))
# print(hists('L0_PT','[MeV/$c$]'))
# print(hists('pi_Omegac_1_PT','[MeV/$c$]'))
# print(hists('pi_Omegac_2_PT','[MeV/$c$]'))
# print(hists('pi_PT','[MeV/$c$]'))
# #print(hists('pi_mi_Omegac_PT','[MeV/$c$]'))
# print(hists('K_PT','[MeV/$c$]'))
# print(hists('pr_PT','[MeV/$c$]'))

# #IPCHI2_OWNPV
# print(hists('Omegac_IPCHI2_OWNPV','')) 
# # print(hists('Omega_IPCHI2_OWNPV',''))
# print(hists('Xi_IPCHI2_OWNPV',''))
# print(hists('L0_IPCHI2_OWNPV',''))
# print(hists('pi_Omegac_1_IPCHI2_OWNPV',''))
# print(hists('pi_Omegac_2_IPCHI2_OWNPV',''))
# print(hists('pi_IPCHI2_OWNPV',''))
# #print(hists('pi_mi_Omegac_IPCHI2_OWNPV',''))
# print(hists('K_IPCHI2_OWNPV',''))
# print(hists('pr_IPCHI2_OWNPV',''))

# #ID
# print(hists('Omegac_IP_OWNPV','')) 
# #print(hists('Omega_IP_OWNPV',''))
# print(hists('Xi_IP_OWNPV',''))
# print(hists('L0_IP_OWNPV',''))
# print(hists('pi_Omegac_1_IP_OWNPV',''))
# print(hists('pi_Omegac_2_IP_OWNPV',''))
# print(hists('pi_IP_OWNPV',''))
# #print(hists('pi_mi_Omegac_IP_OWNPV',''))
# print(hists('K_IP_OWNPV',''))
# print(hists('pr_IP_OWNPV',''))

#--------- nur p, pi, K -----------------------------------

# #TRACK_CHI2NDOF
# print(hists('pi_Omegac_1_TRACK_CHI2NDOF',''))
# print(hists('pi_Omegac_2_TRACK_CHI2NDOF',''))
# print(hists('pi_TRACK_CHI2NDOF',''))
# #print(hists('pi_mi_Omegac_TRACK_CHI2NDOF',''))
# print(hists('K_TRACK_CHI2NDOF',''))
# print(hists('pr_TRACK_CHI2NDOF',''))

#ProbNNk
# print(hists('pi_Omegac_1_ProbNNk',''))
# print(hists('pi_Omegac_2_ProbNNk',''))
# print(hists('pi_ProbNNk',''))
#print(hists('pi_mi_Omegac_ProbNNk',''))
# print(hists('K_ProbNNk',''))
# print(hists('pr_ProbNNk',''))

# #ProbNNp
# print(hists('pi_Omegac_1_ProbNNp',''))
# print(hists('pi_Omegac_2_ProbNNp',''))
# print(hists('pi_ProbNNp',''))
# #print(hists('pi_mi_Omegac_ProbNNp',''))
# print(hists('K_ProbNNp',''))
# print(hists('pr_ProbNNp',''))

# #ProbNNpi
# print(hists('pi_Omegac_1_ProbNNpi',''))
# print(hists('pi_Omegac_2_ProbNNpi',''))
#print(hists('pi_Xi_ProbNNpi',''))
# #print(hists('pi_mi_Omegac_ProbNNpi',''))
# print(hists('K_ProbNNpi',''))
# print(hists('pr_ProbNNpi',''))

# #PIDK
# print(hists('pi_Omegac_1_PIDK',''))
# print(hists('pi_Omegac_2_PIDK',''))
# print(hists('pi_Xi_PIDK',''))
# #print(hists('pi_mi_Omegac_PIDK',''))
print(hists('K_PIDK',''))
#print(hists('pr_PIDK',''))

# #PIDp
# print(hists('pi_Omegac_1_PIDp',''))
# print(hists('pi_Omegac_2_PIDp',''))
# print(hists('pi_PIDp',''))
# #print(hists('pi_mi_Omegac_PIDp',''))
# print(hists('K_PIDp',''))
# print(hists('pr_PIDp',''))


# #------------- nur Omegac, Xi/Omega, L0-----------
# #FD_OWNPV
# print(hists('Omegac_FD_OWNPV',''))
# # print(hists('Omega_FD_OWNPV',''))
# print(hists('Xi_FD_OWNPV',''))
# print(hists('L0_FD_OWNPV',''))

# #FDCHI2_OWNPV
# print(hists('Omegac_FDCHI2_OWNPV',''))
# # print(hists('Omega_FDCHI2_OWNPV',''))
# print(hists('Xi_FDCHI2_OWNPV',''))
# print(hists('L0_FDCHI2_OWNPV',''))

# #ENDVERTEX_CHI2
# print(hists('Omegac_ENDVERTEX_CHI2',''))
# #print(hists('Omega_ENDVERTEX_CHI2',''))
# print(hists('Xi_ENDVERTEX_CHI2',''))
# print(hists('L0_ENDVERTEX_CHI2',''))
