import numpy as np
import matplotlib.pyplot as plt


#beliebige datenpunkte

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


#bsp) gauss
data= np.random.normal(0,1,10000)
breite1,interval1=interval(data,0.95)
print('Breite Gauss: ',breite1)
print('Intervall Gauss: ',interval1)

plt.figure()
plt.hist(data, bins=100)
plt.axvline(interval1[0], color='red', linestyle='--',label='x_l: '+str(round(interval1[0], 5)))
plt.axvline(interval1[1], color='red', linestyle='--',label='x_r: '+str(round(interval1[1], 5)))
plt.title('Gaußverteilung mit 95%-Intervall')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.savefig('Plots_v_95/gauss.pdf')
plt.show()



#bsp) exp
data=np.random.exponential(2,10000)
breite2,interval2=interval(data,0.95)
print('Breite Exp.: ',breite2)
print('Intervall Exp.: ',interval2)

plt.figure()
plt.hist(data, bins=100)
plt.axvline(interval2[0], color='red', linestyle='--',label='x_l: ' + str(round(interval2[0], 5)))
plt.axvline(interval2[1], color='red', linestyle='--',label='x_r: ' + str(round(interval2[1], 5)))
plt.title('Exp.verteilung mit 95%-Intervall')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.savefig('Plots_v_95/exp.pdf')
plt.show()

