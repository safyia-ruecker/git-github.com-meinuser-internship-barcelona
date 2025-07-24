
import ROOT as R
import pandas as pd
import matplotlib.pyplot as plt

df = R.ROOT.RDataFrame('TupleOmega2LambdaK/DecayTree', 'Omega2LambdaK_LLL.root')
pd1 = pd.DataFrame(df.AsNumpy(columns=['Omega_ENDVERTEX_Z','Omega_M','Omega_MM']))

#print(df.GetColumnNames())

plt.figure()
plt.hist(pd1['Omega_M'],bins=50) #wenn W: density=True
plt.xlabel(' m($\Omega^{-}$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.savefig('Plots_1/Plot_Omega_M.pdf')

plt.figure()
plt.hist(pd1['Omega_MM'],bins=50)
plt.xlabel(' m($\Omega^{-}$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.savefig('Plots_1/Plot_Omega_MM.pdf')
#------------andere Datei mit DDL,DDD,LLL im Vergleich-----------

df2 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_DDL/DecayTree', '00229336_00000001_1.hyperons.root')
df3 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_LLL/DecayTree', '00229336_00000001_1.hyperons.root')
df4 = R.ROOT.RDataFrame('TupleOmegac2XiPiKPi_DDD/DecayTree', '00229336_00000001_1.hyperons.root')

pd2 = pd.DataFrame(df2.AsNumpy(columns=['Omegac_M','Xi_M','Omegac_PT','Xi_PX','Xi_PY','Xi_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ'
,'pi_Omegac_1_M','pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','K_PX','K_PY','K_PZ','K_M']))
pd3 = pd.DataFrame(df3.AsNumpy(columns=['Omegac_M','Xi_M','Omegac_PT','Xi_PX','Xi_PY','Xi_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ'
,'pi_Omegac_1_M','pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','K_PX','K_PY','K_PZ','K_M']))
pd4 = pd.DataFrame(df4.AsNumpy(columns=['Omegac_M','Xi_M','Omegac_PT','Xi_PX','Xi_PY','Xi_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ'
,'pi_Omegac_1_M','pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','K_PX','K_PY','K_PZ','K_M']))

print('Variablen von 2.Datei:')
#print(df2.GetColumnNames())

#Plots Massen Omega_c im Vergleich
plt.figure()
plt.hist(pd2['Omegac_M'],bins=50,label='DDL',color='green')
plt.hist(pd3['Omegac_M'],bins=50,label='LLL',color='red')
plt.hist(pd4['Omegac_M'],bins=50,label='DDD',color='blue')
plt.xlabel(' m($\Omega^{0}_c$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_Omegac_M.pdf')

#Abstand zu Referenzwert
plt.figure()
plt.hist(abs(pd2['Omegac_M']-2695),bins=50,label='DDL',color='green')
plt.hist(abs(pd3['Omegac_M']-2695),bins=50,label='LLL',color='red')
plt.hist(abs(pd4['Omegac_M']-2695),bins=50,label='DDD',color='blue')
plt.xlabel(' |m($\Omega^{0}_c$)-2695MeV/$c^2$|')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_abs_Omegac_M.pdf')

#Plots Massen Xi im Vergleich
plt.figure()
plt.hist(pd3['Xi_M'],bins=50,label='LLL',color='red',histtype='step')  
plt.hist(pd2['Xi_M'],bins=50,label='DDL',color='green',histtype='step')
plt.hist(pd4['Xi_M'],bins=50,label='DDD',color='blue',histtype='step')
plt.xlabel(' m($\Xi^{-}$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_Xi.pdf')

#normiert(W-dichte) Masse Xi
plt.figure()
plt.hist(pd3['Xi_M'],bins=50,label='LLL',color='red',histtype='step',density=True)  
plt.hist(pd2['Xi_M'],bins=50,label='DDL',color='green',histtype='step',density=True)
plt.hist(pd4['Xi_M'],bins=50,label='DDD',color='blue',histtype='step',density=True)
plt.xlabel(' m($\Xi^{-}$) [MeV/$c^2$]')
plt.ylabel('normierte Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_norm_Xi.pdf')

#Plot P_T von Omega_c #ist das Impuls oder Masse wegen Einheit? 
plt.figure()
plt.hist(pd3['Omegac_PT'],bins=50,label='LLL',color='red',histtype='step')  
plt.hist(pd2['Omegac_PT'],bins=50,label='DDL',color='green',histtype='step')
plt.hist(pd4['Omegac_PT'],bins=50,label='DDD',color='blue',histtype='step')
plt.xlim(0,10000)
plt.xlabel('$P_T$($\Omega^{0}_c$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_P_T_omegac.pdf')

#invariante Masse von Xi,K,pi1,pi2 berechnen (omega_c)
import numpy as np

def m_inv(px_Xi,py_Xi,pz_Xi,m_Xi,px_K,py_K,pz_K,m_K,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2):
    
    E_Xi=np.sqrt(px_Xi**2+py_Xi**2+pz_Xi**2+m_Xi**2)
    E_K=np.sqrt(px_K**2+py_K**2+pz_K**2+m_K**2)
    E_pi1=np.sqrt(px_pi1**2+py_pi1**2+pz_pi1**2+m_pi1**2)
    E_pi2=np.sqrt(px_pi2**2+py_pi2**2+pz_pi2**2+m_pi2**2)

    E_tot= E_Xi+E_K+E_pi1+E_pi2
    px_tot= px_Xi+px_K+px_pi1+px_pi2
    py_tot= py_Xi+py_K+py_pi1+py_pi2
    pz_tot= pz_Xi+pz_K+pz_pi1+pz_pi2

    m_inv=np.sqrt(E_tot**2-px_tot**2-py_tot**2-pz_tot**2)

    return m_inv


#DDL
px_Xi=np.array(pd2['Xi_PX'])
py_Xi=np.array(pd2['Xi_PY'])
pz_Xi=np.array(pd2['Xi_PZ'])
m_Xi=np.array(pd2['Xi_M'])

px_K=np.array(pd2['K_PX'])
py_K=np.array(pd2['K_PY'])
pz_K=np.array(pd2['K_PZ'])
m_K=np.array(pd2['K_M'])

px_pi1=np.array(pd2['pi_Omegac_1_PX'])
py_pi1=np.array(pd2['pi_Omegac_1_PY'])
pz_pi1=np.array(pd2['pi_Omegac_1_PZ'])
m_pi1=np.array(pd2['pi_Omegac_1_M'])

px_pi2=np.array(pd2['pi_Omegac_2_PX'])
py_pi2=np.array(pd2['pi_Omegac_2_PY'])
pz_pi2=np.array(pd2['pi_Omegac_2_PZ'])
m_pi2=np.array(pd2['pi_Omegac_2_M'])

m_ddl=m_inv(px_Xi,py_Xi,pz_Xi,m_Xi,px_K,py_K,pz_K,m_K,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)

#LLL
px_Xi=np.array(pd3['Xi_PX'])
py_Xi=np.array(pd3['Xi_PY'])
pz_Xi=np.array(pd3['Xi_PZ'])
m_Xi=np.array(pd3['Xi_M'])

px_K=np.array(pd3['K_PX'])
py_K=np.array(pd3['K_PY'])
pz_K=np.array(pd3['K_PZ'])
m_K=np.array(pd3['K_M'])

px_pi1=np.array(pd3['pi_Omegac_1_PX'])
py_pi1=np.array(pd3['pi_Omegac_1_PY'])
pz_pi1=np.array(pd3['pi_Omegac_1_PZ'])
m_pi1=np.array(pd3['pi_Omegac_1_M'])

px_pi2=np.array(pd3['pi_Omegac_2_PX'])
py_pi2=np.array(pd3['pi_Omegac_2_PY'])
pz_pi2=np.array(pd3['pi_Omegac_2_PZ'])
m_pi2=np.array(pd3['pi_Omegac_2_M'])

m_lll=m_inv(px_Xi,py_Xi,pz_Xi,m_Xi,px_K,py_K,pz_K,m_K,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)
#DDD
px_Xi=np.array(pd4['Xi_PX'])
py_Xi=np.array(pd4['Xi_PY'])
pz_Xi=np.array(pd4['Xi_PZ'])
m_Xi=np.array(pd4['Xi_M'])

px_K=np.array(pd4['K_PX'])
py_K=np.array(pd4['K_PY'])
pz_K=np.array(pd4['K_PZ'])
m_K=np.array(pd4['K_M'])

px_pi1=np.array(pd4['pi_Omegac_1_PX'])
py_pi1=np.array(pd4['pi_Omegac_1_PY'])
pz_pi1=np.array(pd4['pi_Omegac_1_PZ'])
m_pi1=np.array(pd4['pi_Omegac_1_M'])

px_pi2=np.array(pd4['pi_Omegac_2_PX'])
py_pi2=np.array(pd4['pi_Omegac_2_PY'])
pz_pi2=np.array(pd4['pi_Omegac_2_PZ'])
m_pi2=np.array(pd4['pi_Omegac_2_M'])


m_ddd=m_inv(px_Xi,py_Xi,pz_Xi,m_Xi,px_K,py_K,pz_K,m_K,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)

plt.figure()

plt.hist(m_ddl, bins=20,label='DDL')
plt.hist(m_lll, bins=20, label='LLL')
plt.hist(m_ddd, bins=20, label='DDD')

plt.xlim(2500, 2900)
plt.xlabel('m($\Xi^{-}$ $K^{-}$ $\pi^{+}$ $\pi^{+}$)')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_m_inv.pdf')
plt.show()

plt.figure()

plt.hist(m_ddl-2695, bins=20,label='DDL')
plt.hist(m_lll-2695, bins=20, label='LLL')
plt.hist(m_ddd-2695, bins=20, label='DDD')

#plt.xlim(2500, 2900)
plt.xlabel('m($\Xi^{-}$ $K^{-}$ $\pi^{+}$ $\pi^{+}$)-2695MeV/$c^2$')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_2/Plot_m_inv_0.pdf')
plt.show()