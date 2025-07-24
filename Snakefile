track_types1 = ['LL', 'DD']
track_types2 = ['LLL', 'DDL', 'DDD']

rule main:
    input:
        expand('Plots_zerfall3/Omegac_M_{track_type2}_{track_type1}_161718ud.pdf',
               track_type1=track_types1,
               track_type2=track_types2),
        expand('Plots_zerfall2/Omegac_M_{track_type2}_161718ud.pdf',
               track_type2=track_types2),
        expand('Plots_zerfall1/Omegac_M_{track_type2}_161718ud.pdf',
               track_type2=track_types2)

# zerfall 1 (Xi_K_pi_pi)
rule plotten_1:
    output: 'Plots_zerfall1/Omegac_M_{track_type2}_161718ud.pdf'
    shell: 'python files_direct_Omegac_M.py -ttt {wildcards.track_type2} -d 1'

# zerfall 2 (Omega_3pi)
rule plotten_2:
    output: 'Plots_zerfall2/Omegac_M_{track_type2}_161718ud.pdf'
    shell: 'python files_direct_Omegac_M.py -ttt {wildcards.track_type2} -d 2'

# zerfall 3 (Xi_K0_pi)
rule plotten_3:
    output: 'Plots_zerfall3/Omegac_M_{track_type2}_{track_type1}_161718ud.pdf'
    shell: 'python files_direct_Omegac_M.py -tt {wildcards.track_type1} -ttt {wildcards.track_type2} -d 3'

