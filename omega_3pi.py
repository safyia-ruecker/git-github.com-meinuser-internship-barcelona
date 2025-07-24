import ROOT as R
import pandas as pd
import matplotlib.pyplot as plt


#------------DDL,DDD,LLL im Vergleich-----------

df2 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_DDL/DecayTree', '00229334_00000004_1.hyperons.root')
df3 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_LLL/DecayTree', '00229334_00000004_1.hyperons.root')
df4 = R.ROOT.RDataFrame('TupleOmegac2OmegaPiPiPi_DDD/DecayTree', '00229334_00000004_1.hyperons.root').Filter("K_PT > 150 && K_PIDK > 5")


#print(df2.GetColumnNames())


pd2 = pd.DataFrame(df2.AsNumpy(columns=['Omegac_M','Omega_M','Omega_PX','Omega_PY','Omega_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ','pi_Omegac_1_M'
,'pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','pi_mi_Omegac_PX','pi_mi_Omegac_PY','pi_mi_Omegac_PZ','pi_mi_Omegac_M']))
pd3 = pd.DataFrame(df3.AsNumpy(columns=['Omegac_M','Omega_M','Omega_PX','Omega_PY','Omega_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ','pi_Omegac_1_M'
,'pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','pi_mi_Omegac_PX','pi_mi_Omegac_PY','pi_mi_Omegac_PZ','pi_mi_Omegac_M']))
pd4 = pd.DataFrame(df4.AsNumpy(columns=['Omegac_M','Omega_M','Omega_PX','Omega_PY','Omega_PZ','pi_Omegac_1_PX','pi_Omegac_1_PY','pi_Omegac_1_PZ','pi_Omegac_1_M'
,'pi_Omegac_2_PX','pi_Omegac_2_PY','pi_Omegac_2_PZ','pi_Omegac_2_M','pi_mi_Omegac_PX','pi_mi_Omegac_PY','pi_mi_Omegac_PZ','pi_mi_Omegac_M']))

print("DDL:", len(pd2))
print("LLL:", len(pd3))
print("DDD:", len(pd4))


#Plots Massen Omega_c im Vergleich
plt.figure()
plt.hist(pd2['Omegac_M'],bins=50,label='DDL',color='green',histtype='step')
plt.hist(pd3['Omegac_M'],bins=50,label='LLL',color='red',histtype='step')
plt.hist(pd4['Omegac_M'],bins=50,label='DDD',color='blue',histtype='step')
plt.xlim(2500,2850)
plt.xlabel(' m($\Omega^{0}_c$) [MeV/$c^2$]')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_o_3pi/Plot_Omegac_M.pdf')


#invariante Masse von Omega,pi1,pi2,pi3 berechnen (omega_c)
import numpy as np

def m_inv(px_O,py_O,pz_O,m_O,px_pi3,py_pi3,pz_pi3,m_pi3,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2):
    
    E_O=np.sqrt(px_O**2+py_O**2+pz_O**2+m_O**2)
    E_pi3=np.sqrt(px_pi3**2+py_pi3**2+pz_pi3**2+m_pi3**2)
    E_pi1=np.sqrt(px_pi1**2+py_pi1**2+pz_pi1**2+m_pi1**2)
    E_pi2=np.sqrt(px_pi2**2+py_pi2**2+pz_pi2**2+m_pi2**2)

    E_tot= E_O+E_pi3+E_pi1+E_pi2
    px_tot= px_O+px_pi3+px_pi1+px_pi2
    py_tot= py_O+py_pi3+py_pi1+py_pi2
    pz_tot= pz_O+pz_pi3+pz_pi1+pz_pi2

    m_inv=np.sqrt(E_tot**2-px_tot**2-py_tot**2-pz_tot**2)

    return m_inv


#DDL
px_O=np.array(pd2['Omega_PX'])
py_O=np.array(pd2['Omega_PY'])
pz_O=np.array(pd2['Omega_PZ'])
m_O=np.array(pd2['Omega_M'])

px_pi3=np.array(pd2['pi_mi_Omegac_PX'])
py_pi3=np.array(pd2['pi_mi_Omegac_PY'])
pz_pi3=np.array(pd2['pi_mi_Omegac_PZ'])
m_pi3=np.array(pd2['pi_mi_Omegac_M'])

px_pi1=np.array(pd2['pi_Omegac_1_PX'])
py_pi1=np.array(pd2['pi_Omegac_1_PY'])
pz_pi1=np.array(pd2['pi_Omegac_1_PZ'])
m_pi1=np.array(pd2['pi_Omegac_1_M'])

px_pi2=np.array(pd2['pi_Omegac_2_PX'])
py_pi2=np.array(pd2['pi_Omegac_2_PY'])
pz_pi2=np.array(pd2['pi_Omegac_2_PZ'])
m_pi2=np.array(pd2['pi_Omegac_2_M'])

m_ddl=m_inv(px_O,py_O,pz_O,m_O,px_pi3,py_pi3,pz_pi3,m_pi3,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)

#LLL
px_O=np.array(pd3['Omega_PX'])
py_O=np.array(pd3['Omega_PY'])
pz_O=np.array(pd3['Omega_PZ'])
m_O=np.array(pd3['Omega_M'])

px_pi3=np.array(pd3['pi_mi_Omegac_PX'])
py_pi3=np.array(pd3['pi_mi_Omegac_PY'])
pz_pi3=np.array(pd3['pi_mi_Omegac_PZ'])
m_pi3=np.array(pd3['pi_mi_Omegac_M'])

px_pi1=np.array(pd3['pi_Omegac_1_PX'])
py_pi1=np.array(pd3['pi_Omegac_1_PY'])
pz_pi1=np.array(pd3['pi_Omegac_1_PZ'])
m_pi1=np.array(pd3['pi_Omegac_1_M'])

px_pi2=np.array(pd3['pi_Omegac_2_PX'])
py_pi2=np.array(pd3['pi_Omegac_2_PY'])
pz_pi2=np.array(pd3['pi_Omegac_2_PZ'])
m_pi2=np.array(pd3['pi_Omegac_2_M'])

m_lll=m_inv(px_O,py_O,pz_O,m_O,px_pi3,py_pi3,pz_pi3,m_pi3,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)
#DDD
px_O=np.array(pd4['Omega_PX'])
py_O=np.array(pd4['Omega_PY'])
pz_O=np.array(pd4['Omega_PZ'])
m_O=np.array(pd4['Omega_M'])

px_pi3=np.array(pd4['pi_mi_Omegac_PX'])
py_pi3=np.array(pd4['pi_mi_Omegac_PY'])
pz_pi3=np.array(pd4['pi_mi_Omegac_PZ'])
m_pi3=np.array(pd4['pi_mi_Omegac_M'])

px_pi1=np.array(pd4['pi_Omegac_1_PX'])
py_pi1=np.array(pd4['pi_Omegac_1_PY'])
pz_pi1=np.array(pd4['pi_Omegac_1_PZ'])
m_pi1=np.array(pd4['pi_Omegac_1_M'])

px_pi2=np.array(pd4['pi_Omegac_2_PX'])
py_pi2=np.array(pd4['pi_Omegac_2_PY'])
pz_pi2=np.array(pd4['pi_Omegac_2_PZ'])
m_pi2=np.array(pd4['pi_Omegac_2_M'])

m_ddd=m_inv(px_O,py_O,pz_O,m_O,px_pi3,py_pi3,pz_pi3,m_pi3,px_pi1,py_pi1,pz_pi1,m_pi1,px_pi2,py_pi2,pz_pi2,m_pi2)

#inavriante massen
plt.figure()

plt.hist(m_ddl, bins=30,label='DDL',histtype='step')
plt.hist(m_lll, bins=30, label='LLL',histtype='step')
plt.hist(m_ddd, bins=30, label='DDD',histtype='step')

plt.xlim(2500, 2900)
plt.xlabel('m($\Omega^{-}$ $\pi^{-}$ $\pi^{+}$ $\pi^{+}$)')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_o_3pi/Plot_m_inv.pdf')
plt.show()

#normiert
plt.figure()

plt.hist(m_ddl, bins=30,label='DDL',histtype='step',density=True)
plt.hist(m_lll, bins=30, label='LLL',histtype='step',density=True)
plt.hist(m_ddd, bins=30, label='DDD',histtype='step',density=True)

plt.xlim(2500, 2900)
plt.xlabel('m($\Omega^{-}$ $\pi^{-}$ $\pi^{+}$ $\pi^{+}$)')
plt.ylabel('normierte Häufigkeit')
plt.legend()
plt.savefig('Plots_o_3pi/Plot_m_inv_n.pdf')
plt.show()

#abstand um 0
plt.figure()

plt.hist(m_ddl-2695, bins=30,label='DDL',histtype='step')
plt.hist(m_lll-2695, bins=30, label='LLL',histtype='step')
plt.hist(m_ddd-2695, bins=30, label='DDD',histtype='step')

plt.xlabel('m($\Omega^{-}$ $\pi^{-}$ $\pi^{+}$ $\pi^{+}$)-2695MeV/$c^2$')
plt.ylabel('Häufigkeit')
plt.legend()
plt.savefig('Plots_o_3pi/Plot_m_inv_0.pdf')
plt.show()