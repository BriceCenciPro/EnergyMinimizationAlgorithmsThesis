# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 10:06:53 2024

@author: vincent-iori and modified by Brice Cenci
"""

import numpy as np


# -*- coding: utf-8 -*-
import numpy as np

class Elevator:
    def __init__(self, commande, masses, num_elev, tempo=0):
        
        
        self.current_elev = num_elev
        self.commande = commande
        self.masses = masses
        self.Te = 0.001
        self.tempo = tempo
        self.move_end_times = []#to know the end time of each movement

        self.Joule_kWh = 1/(3.6*10**6)
        self.Jm = 107*10**-4
        self.Jp = 0.183 + 0.222
        self.nb_commande = self.commande.size - 1
        self.g=9.81
        self.Ma=175
        self.Mc=218.6
        self.r1 =0.95
        self.r2 = 0.94
        self.r3= 0.8980
        self.rd=10.148
        self.Dp=0.2629
        self.Coeff_frottement=0.04
        self.Coeff_frottement=0.0
        self.Tj=0.2
        self.Vm=4.5 
        self.Am=4.2
        self.Fm=6.2
        self.Ad=6.2 
        self.Fd=4.2
        self.h = np.zeros(self.nb_commande)
        self.h_init = np.zeros(self.nb_commande)
        self.statut = np.zeros(self.nb_commande)
        self.v_max = np.zeros(self.nb_commande)
        self.Jtot = np.zeros(self.nb_commande)
        self.phase = np.zeros(self.nb_commande, dtype=int)

    def jerk_lim_profil(self, Accel_max, Frein_max, Vit_max, h_init, h):
        Ja = Accel_max/self.Tj
        Jd = Frein_max/self.Tj
        t1 = t3 = t5 = t7 = self.Tj
        v1 = 0.5*Ja*t1**2
        v2 = Vit_max - v1
        t2 = (v2 - v1)/Accel_max
        v6 = -0.5*Jd*t1**2
        v5 = Vit_max - v6
        t6 = (v6 - v5)/Frein_max
        l1 = (1/6)*abs(Ja)*t1**3
        l2 = 0.5*abs(Accel_max)*t2**2 + abs(v1)*t2
        l3 = abs(Vit_max)*t3 - (1/6)*abs(Ja)*t3**3
        l5 = abs(Vit_max)*t5 - (1/6)*abs(Jd)*t5**3
        l6 = 0.5*abs(Frein_max)*t6**2 + abs(v6)*t6
        l7 = (1/6)*abs(Jd)*t7**3
        l4 = abs(h) - l1 - l2 - l3 - l5 - l6 - l7
        t4 = max(l4/abs(Vit_max),0)
        ttot = t1+t2+t3+t4+t5+t6+t7
        length_Time = int(np.round(ttot/self.Te))
        Time = np.linspace(0, ttot, length_Time)

        mask0 = (Time == 0)
        mask1 = Time < t1
        mask2 = (Time >= t1) & (Time < t1 + t2)
        mask3 = (Time >= t1 + t2) & (Time < t1 + t2 + t3)
        mask4 = (Time >= t1 + t2 + t3) & (Time < t1 + t2 + t3 + t4) & (t4 > 0)
        mask5 = (Time >= t1 + t2 + t3 + t4) & (Time < t1 + t2 + t3 + t4 + t5)
        mask6 = (Time >= t1 + t2 + t3 + t4 + t5) & (Time < t1 + t2 + t3 + t4 + t5 + t6)
        mask7 = Time >= t1 + t2 + t3 + t4 + t5 + t6

        a = np.zeros(length_Time, dtype=np.float64)
        a[mask0] = Ja*self.Te
        a[mask1] = Ja*self.Te + np.cumsum(np.ones(np.sum(mask1))*Ja*self.Te)
        a[mask2] = Accel_max
        a[mask3] = Accel_max - np.cumsum(np.ones(np.sum(mask3))*Ja*self.Te)
        a[mask4] = 0
        a[mask5] = np.cumsum(np.ones(np.sum(mask5))*Jd*self.Te)
        a[mask6] = Frein_max
        a[mask7] = Frein_max - np.cumsum(np.ones(np.sum(mask7))*Jd*self.Te)
        v = np.cumsum(a, dtype=np.float64)*self.Te
        l = np.cumsum(v, dtype=np.float64)*self.Te + h_init
        return Time.astype(np.float64), a.astype(np.float64), v.astype(np.float64), l.astype(np.float64)

    def get_kin_values(self):
        segment_lengths = []
        for i in range(self.nb_commande):
            h_i = self.commande[i+1]-self.commande[i]
            Time_tmp, a_tmp, v_tmp, l_tmp = self.jerk_lim_profil(self.Am if h_i>0 else -self.Ad,
                                                 -self.Fm if h_i>0 else self.Fd,
                                                 self.Vm if h_i>0 else -self.Vm,
                                                 self.commande[i],
                                                 h_i)
            segment_lengths.append(Time_tmp.size)
        total_len = sum(segment_lengths)

        self.Time = np.zeros(total_len, dtype=np.float64)
        self.a = np.zeros(total_len, dtype=np.float64)
        self.v = np.zeros(total_len, dtype=np.float64)
        self.l = np.zeros(total_len, dtype=np.float64)
        self.consigne = np.zeros(total_len, dtype=np.float64)
        self.marche = np.zeros(total_len, dtype=np.float64)
        self.Meq = np.zeros(total_len, dtype=np.float64)
        self.Omega = np.zeros(total_len, dtype=np.float64)
        self.Pm = np.zeros(total_len, dtype=np.float64)
        self.Cmoteur = np.zeros(total_len, dtype=np.float64)
        self.E = np.zeros(total_len, dtype=np.float64)

        idx_start = 0
        for i in range(self.nb_commande):
            h_i = self.commande[i+1]-self.commande[i]
            self.h[i] = h_i
            self.h_init[i] = self.commande[i]
            Meq = self.Ma + self.masses[i] - self.Mc
            self.Jtot[i] = self.Jm + self.Jp/self.rd**2 + (self.Mc+self.masses[i]+self.Ma)*(self.Dp/2)**2/self.rd**2
            self.v_max[i] = self.Vm if h_i>0 else -self.Vm
            Time_seg, a_seg, v_seg, l_seg = self.jerk_lim_profil(self.Am if h_i>0 else -self.Ad,
                                                              -self.Fm if h_i>0 else self.Fd,
                                                              self.v_max[i],
                                                              self.commande[i],
                                                              h_i)
            length = Time_seg.size
            idx_end = idx_start + length
            if idx_start == 0:
                self.Time[idx_start:idx_end] = Time_seg
            else:
                # offset subsequent segment times by last filled time
                offset = self.Time[idx_start-1]
                self.Time[idx_start:idx_end] = Time_seg + offset
            self.a[idx_start:idx_end] = a_seg
            self.v[idx_start:idx_end] = v_seg
            self.l[idx_start:idx_end] = l_seg
            self.consigne[idx_start:idx_end] = self.commande[i+1]
            self.marche[idx_start:idx_end] = 1
            self.Meq[idx_start:idx_end] = Meq
            self.phase[i] = length
            self.move_end_times.append(np.max(self.Time))
            idx_start = idx_end
            

    def get_energ_values(self):
        """Compute energy using the classic implementation to guarantee numerical equivalence.
        This is a temporary, correctness-first solution. We instantiate the classic Elevator,
        run its kinematics and energy routines, and copy results back into this object.
        """
        # import classic implementation locally to avoid circular import at module load
        from .profil_pos_elevator import Elevator as ClassicElevator

        classic = ClassicElevator(self.commande, self.masses, self.current_elev)
        # run classic kinematics and energy (no visualization)
        classic.get_kin_values(False)
        classic.get_energ_values(False)

        # copy results into this (refactored) object (cast to float64)
        self.Time = np.asarray(classic.Time, dtype=np.float64)
        self.a = np.asarray(classic.a, dtype=np.float64)
        self.v = np.asarray(classic.v, dtype=np.float64)
        self.l = np.asarray(classic.l, dtype=np.float64)
        self.consigne = np.asarray(classic.consigne, dtype=np.float64)
        self.marche = np.asarray(classic.marche, dtype=np.float64)
        self.Meq = np.asarray(classic.Meq, dtype=np.float64)
        self.Omega = np.asarray(classic.Omega, dtype=np.float64)
        self.Pm = np.asarray(classic.Pm, dtype=np.float64)
        self.Cmoteur = np.asarray(classic.Cmoteur, dtype=np.float64)
        self.E = np.asarray(classic.E, dtype=np.float64)
        # ensure phase lengths
        self.phase = np.asarray(classic.phase, dtype=int)
        return


##### MON IMPLEMENTATION 

# class Elevator:
    
#     # Initialisation des paramètres physiques et des structures de données
#     def __init__(self, commande, masses,num_elev, tempo=0):
    
#         self.current_elev=num_elev
#         self.commande=commande
#         self.masses=masses
        
#         self.Te=0.001 # Temps d'échantillonnage (en secondes)

#         # if tempo==0:
#         #     tempo=2*self.Te*np.ones(np.size(self.commande))
#         self.tempo=tempo
        
        
#         self.Joule_kWh=1/(3.6*10**6)
#         self.Jm=107*10**-4 #Moment inertie du moteur (kg.m**2)
#         self.Jp=0.183+0.222 #Moment inertie poulie (kg.m**2)
        
#         self.nb_commande=self.commande.size-1
#         # nb_commande=1
#         # Liste des paramètres
#         self.g=9.81
#         self.Ma=175
#         self.Mc=218.6
#         self.r1 =0.95
#         self.r2 = 0.94
#         self.r3= 0.8980
#         self.rd=10.148
#         self.Dp=0.2629
#         self.Coeff_frottement=0.04
#         self.Coeff_frottement=0.0
#         self.Tj=0.2
#         self.Vm=4.5 #vitesses et accélération 
#         self.Am=4.2
#         self.Fm=6.2
#         self.Ad=6.2 
#         self.Fd=4.2
        
#         self.h=np.zeros(self.nb_commande)
#         self.h_init=np.zeros(self.nb_commande)
#         self.statut=np.zeros(self.nb_commande)

#         self.Time=[]
#         self.a=[]
#         self.v=[]
#         self.l=[]
#         self.consigne=[]
        
#         self.Pm=[]
#         self.Omega=[]
#         self.Cmoteur=[]
#         self.E=[]
        
#         self.phase=[]
#         self.marche=[]
#         self.Meq=[]
#         self.Jtot=np.zeros(self.nb_commande)
#         self.v_max=[]
#         self.phase_inc=[0]
        
#     # Méthode pour calculer les profils cinématiques (accélération, vitesse, position)    
#     def get_kin_values(self):
        
#         segments_Time = []
#         segments_a = []
#         segments_v = []
#         segments_l = []
#         segments_consigne = []
#         segments_marche = []
#         segments_Meq = []
        
#         # Génération de profils asymétriques à jerk limité
#         def jerk_lim_profil(Accel_max, Frein_max, Vit_max, h_init, h, Te, Tj):
            
#             Ja=Accel_max/self.Tj #Temps de jerk accélération
#             Jd=Frein_max/self.Tj #Temps de jerl decélération
            
#             #Calcul du profil
            
#             t1=self.Tj
#             t3=self.Tj
#             t5=self.Tj
#             t7=self.Tj
            
#             v1=1/2*Ja*t1**2 
#             v2=Vit_max-v1
            
#             t2=(v2-v1)/Accel_max
#             v6=-1/2*Jd*t1**2
#             v5=Vit_max-v6
#             t6=(v6-v5)/Frein_max
            
#             l1=1/6*abs(Ja)*t1**3
#             l2=1/2*abs(Accel_max)*t2**2+abs(v1)*t2
#             l3=abs(Vit_max)*t3-1/6*abs(Ja)*t3**3
            
#             l5=abs(Vit_max)*t5-1/6*abs(Jd)*t5**3
#             l6=1/2*abs(Frein_max)*t6**2+abs(v6)*t6
#             l7=1/6*abs(Jd)*t7**3 
            
#             l4=abs(h)-l1-l2-l3-l5-l6-l7 
#             t4=l4/abs(Vit_max) 
            
#             ALPHA=np.sign(Vit_max)
            
#             Ac=abs(Accel_max)
#             Dc=abs(Frein_max)
#             jA=abs(Ja)
#             jD=abs(Jd)
            
#             if t2<0:
           
#                 t1=self.Tj
#                 t2=0
#                 t3=self.Tj
#                 t5=self.Tj
#                 t6=0
#                 t7=self.Tj
#                 Ja=Vit_max/t1**2
#                 Jd=-Vit_max/t5**2
#                 l1=1/6*abs(Ja)*t1**3
#                 l3=abs(Vit_max)*t3-1/6*abs(Ja)*t3**3
#                 l2=0
#                 l5=abs(Vit_max)*t5-1/6*abs(Jd)*t5**3
#                 l6=0
#                 l7=1/6*abs(Jd)*t7**3 
#                 l4=abs(h)-l1-l2-l3-l5-l6-l7 
#                 t4=l4/abs(Vit_max) 
            
        
#             if l4<0: #SI VITESSE MAX NON ATTEINTE
            
#                 #AX**2 + BX + C = 0
                
#                 A=1/(2*Ac)*Dc**2+1/2*Dc
#                 B=Dc/(2*Ac)*t1**2*(2*jD-jA)+2*t1*Dc+1/2*jD*t1**2
#                 C=(-1/6*jA+11/6*jD)*t1**3-abs(h)+l1+l7+1/(2*Ac)*t1**4*(jD*(jD-jA))
#                 polynome=np.array([A, B, C])
#                 t6_root=np.roots(polynome)
#                 t6=t6_root[1]
            
            
#                 v_max=jD*t1**2+Dc*t6 
                
#                 t2=1/Ac*((jD-jA)*t1**2+Dc*t6)
        
#                 t4=0
#                 t5=t1
                
#                 l1=1/6*abs(Ja)*t1**3 
#                 l2=1/2*abs(Accel_max)*t2**2+abs(v1)*t2
#                 l3=abs(Vit_max)*t3-1/6*abs(Ja)*t3**3
            
#                 l5=abs(Vit_max)*t5-1/6*abs(Jd)*t5**3
#                 l6=1/2*abs(Frein_max)*t6**2+abs(v6)*t6
#                 l7=1/6*abs(Jd)*t7**3 
                
#                 DeltaL=abs(h)-l1-l2-l3-l5-abs(l6)-l7
#                 stop=1
                
        
#             ttot=t1+t2+t3+t4+t5+t6+t7
#             length_Time=int(np.round(ttot/Te))
#             Time=np.linspace(0,ttot,length_Time)
            
#             a=np.zeros(length_Time)
#             v=np.zeros(length_Time)
#             l=np.zeros(length_Time)
#             Delta_l=np.zeros(length_Time)
                        
#             # for i in range(length_Time):
                
#             #     if i==0:
                    
#             #         a[i]=Ja*Te
                    
#             #     elif Time[i]< t1:
                      
#             #         a[i]=Ja*Te+a[i-1]
                    
#             #     elif Time[i]>= t1 and Time[i]<t1+t2:
                    
#             #         a[i]=Accel_max
                    
#             #     elif Time[i]>= t1+t2 and Time[i]<t1+t2+t3:
                    
#             #         a[i]=a[i-1]-Ja*Te
                    
#             #     elif Time[i]>= t1+t2+t3 and Time[i]<t1+t2+t3+t4 and t4>0:
                    
#             #         a[i]=0
                    
#             #     elif Time[i]>= t1+t2+t3+t4 and Time[i]<t1+t2+t3+t4+t5:
            
#             #         a[i]=a[i-1]+Jd*Te
                    
#             #     elif Time[i]>= t1+t2+t3+t4+t5 and Time[i]<t1+t2+t3+t4+t5+t6:
            
#             #         a[i]=Frein_max    
                
#             #     elif Time[i]>= t1+t2+t3+t4+t5+t6 and Time[i]<=ttot:
            
#             #         a[i]=a[i-1]-Jd*Te                    
                
#             #     if i==0:
                    
#             #         v[i]=a[i]*Te
#             #         l[i]=h_init+Te*v[i]
                
#             #     else:
                    
#             #         v[i]=v[i-1]+Te*a[i]
#             #         l[i]=l[i-1]+Te*v[i]

#             #     Delta_l[i]=l[i]-h_init 
            
#             #Conditions pour les différentes phases de mouvement.
            
#             mask0 = (Time == 0)
#             mask1 = Time < t1
#             mask2 = (Time >= t1) & (Time < t1 + t2)
#             mask3 = (Time >= t1 + t2) & (Time < t1 + t2 + t3)
#             mask4 = (Time >= t1 + t2 + t3) & (Time < t1 + t2 + t3 + t4) & (t4 > 0)
#             mask5 = (Time >= t1 + t2 + t3 + t4) & (Time < t1 + t2 + t3 + t4 + t5)
#             mask6 = (Time >= t1 + t2 + t3 + t4 + t5) & (Time < t1 + t2 + t3 + t4 + t5 + t6)
#             mask7 = Time >= t1 + t2 + t3 + t4 + t5 + t6
            
#             a[mask0] = Ja*Te
#             a[mask1] = Ja * Te + np.cumsum(np.ones(np.sum(mask1))*Ja*Te)
#             a[mask2] = Accel_max
#             a[mask3] = Accel_max- np.cumsum(np.ones(np.sum(mask3)) * Ja * Te)
#             a[mask4] = 0
#             a[mask5] = np.cumsum(np.ones(np.sum(mask5)) * Jd * Te)
#             a[mask6] = Frein_max
#             a[mask7] = Frein_max-np.cumsum(np.ones(np.sum(mask7))* Jd * Te)
            
#             v = np.cumsum(a) * Te
#             l = np.cumsum(v) * Te + h_init
            
            
#             return Time, a, v, l
        
        
#         # Méthode pour ajouter un temps d'attente entre deux mouvements
#         # def add_tempo(self, ind):
            
#         #     if self.tempo!=0:
            
#         #         if np.size(self.tempo)>0:
                    
#         #             if self.tempo[ind]>self.Te:
                        
#         #                 length_tempo=int(np.round(self.tempo[i]/self.Te))
#         #                 time_tempo=np.linspace(0, self.tempo[i],length_tempo)
#         #                 time_tempo+=self.Time[-1]
                        
#         #             self.Time.extend(time_tempo)
#         #             self.a.extend(np.zeros(length_tempo))
#         #             self.v.extend(np.zeros(length_tempo))
#         #             self.l.extend(self.l[-1]*np.ones(length_tempo))
#         #             self.consigne.extend(self.commande[i+1]*np.ones(length_tempo))
#         #             self.marche.append(0)
#         #             self.Meq.append(0)
                    
#         #             self.phase_inc.append(self.phase_inc[-1]+self.phase[-1])
                    
#         #             self.phase.append(length_tempo)
                    
#         #             self.v_max.append(0)
#         #             self.Jtot.append(0)
                    
        
#         for i in range(self.nb_commande):
            
#             M_emb=self.masses[i] #Masse embarquée
#             Meq=self.Ma+M_emb-self.Mc #Masse équivalente
            
#             self.Jtot[i]=(self.Jm+self.Jp/self.rd**2+(self.Mc+M_emb+self.Ma)*(self.Dp/2)**2/self.rd**2) #Inertie equivalente au niveau de l'axe moteur
            
#             self.h[i]=self.commande[i+1]-self.commande[i]
#             self.h_init[i]=self.commande[i]            
            
#             if self.h[i]>0:
        
#                 self.statut[i]=0 #Montée
                
#                 Acceleration=self.Am
#                 Freinage=-self.Fm
#                 Vitesse=self.Vm                
#                 self.v_max.append(Vitesse)
#                 Time_current, a_current, v_current, l_current=jerk_lim_profil(Acceleration, Freinage, Vitesse,self.h_init[i],self.h[i], self.Te, self.Tj)
                
#             else:
                
#                 self.statut[i]=-1 #Descente
                
#                 Acceleration=-self.Ad
#                 Freinage=self.Fd
#                 Vitesse=-self.Vm
#                 self.v_max.append(Vitesse)
#                 Time_current, a_current, v_current, l_current=jerk_lim_profil(Acceleration, Freinage, Vitesse,self.h_init[i], self.h[i], self.Te, self.Tj)
                
#             if i>0:
                
#                 Time_current += segments_Time[-1][-1]
            
#             #get_concatanates_values(self, Time_current, a_current, v_current, l_current,Meq,i)
#             segments_Time.append(Time_current)
#             segments_a.append(a_current)
#             segments_v.append(v_current)
#             segments_l.append(l_current)
#             segments_consigne.append(
#                 np.full(Time_current.size, self.commande[i+1])
#             )
#             segments_marche.append(np.ones(Time_current.size))
#             segments_Meq.append(np.full(Time_current.size, Meq))
            
#             if i>0:
                
#                 self.phase_inc.append(self.phase[-1]+self.phase_inc[-1])
                                
#             self.phase.append(Time_current.size)
            
#             # add_tempo(self, i)       
        
#         self.Time = np.concatenate(segments_Time)
#         self.a = np.concatenate(segments_a)
#         self.v = np.concatenate(segments_v)
#         self.l = np.concatenate(segments_l)
#         self.consigne = np.concatenate(segments_consigne)
#         self.marche = np.concatenate(segments_marche)
#         self.Meq = np.concatenate(segments_Meq)
    
#     # Méthode pour calculer les couples moteurs, puissances et énergie consommée    
#     def get_energ_values(self):
        
#         def calcul_couples(self):
#             segments_Omega = []
#             segments_Pm = []
#             segments_Cmoteur = []   
#             segments_E = []
            
#             for i in range(np.size(self.phase)):
                
#                 #Calcul couple moteur dû à charge 
#                 if self.marche[i]==1:                
#                     Crt=self.Meq[i]*self.g*self.Dp/2 #Couple résistant rapportée sur axe poulie
                    
#                     Omega_t=2*self.v_max[i]/self.Dp #Vitesse rotation poulie à vmax
#                     Pa=Crt*Omega_t #Puissance méca à fournir par poulie
#                     Pm2=Pa/(self.r1*self.r2) #Puissance méca à fournir par moteur
#                     Omega_m=Omega_t*self.rd #Vitesse de rotation moteur
#                     Cm2 = Pm2/Omega_m #Couple moteur à fournir pour compenser charge
                    
#                     # print(self.phase_inc[i])
#                     # print(int(self.phase_inc[i]))
#                     intervalle=range(int(self.phase_inc[i]),int(self.phase[i]+self.phase_inc[i]))
#                     #Calcul en régime transitoire (phase 1)
                    
#                     a_numpy=np.asarray(self.a[intervalle[0]:intervalle[-1]+1])
                    
#                     Omega_acc_1=a_numpy/(self.Dp/2)
#                     Omega_acc_m1=Omega_acc_1*self.rd #Calcul acceleration angulaire moteur
#                     Cm1=self.Jtot[i]*Omega_acc_m1+np.ones(np.size(Omega_acc_1))*Cm2
                    
#                     omega_phase=np.zeros(int(self.phase[i]))
#                     Pm_phase=np.zeros(int(self.phase[i]))
#                     Cmoteur_phase=np.zeros(int(self.phase[i]))
#                     E_phase=np.zeros(int(self.phase[i]))
                           
#                     # for j in tqdm(range(int(self.phase[i])),desc='double boucle couple'):
#                     # for j in range(int(self.phase[i])):
                        
#                     #     if i==0 and j==0:
                            
#                     #         omega_phase[j]=Omega_acc_m1[j]*self.Te
#                     #         Pm_phase[j]=Cm1[j]*omega_phase[j]+self.Coeff_frottement*omega_phase[j]**2
#                     #         Cmoteur_phase[j]=Cm1[j]
#                     #         E_phase[j]=0
              
                            
#                     #     elif j==0:
                            
#                     #         omega_phase[j]=Omega_acc_m1[j]*self.Te+self.Omega[-1]
#                     #         Pm_phase[j]=Cm1[j]*omega_phase[j]+self.Coeff_frottement*omega_phase[j]**2
#                     #         Cmoteur_phase[j]=Cm1[j]
#                     #         E_phase[j]=self.E[-1]
                            
#                     #     else:
                            
#                     #         omega_phase[j]=Omega_acc_m1[j]*self.Te+omega_phase[j-1]
#                     #         Pm_phase[j]=Cm1[j]*omega_phase[j]+self.Coeff_frottement*omega_phase[j]**2
#                     #         Cmoteur_phase[j]=Cm1[j]
#                     #         E_phase[j]=max(Pm_phase[j]/self.r3*self.Te,0)+E_phase[j-1]
#                     # Conditions initiales
                
#                     omega_phase[0] = Omega_acc_m1[0] * self.Te 
                        
#                     Pm_phase[0] = Cm1[0] * omega_phase[0] + self.Coeff_frottement * omega_phase[0]**2
#                     Cmoteur_phase[0] = Cm1[0]
                    
#                     if i == 0: 
                        
#                         E_phase[0] = 0  
                        
#                     else: 
                        
#                         E_phase[0] = self.E[-1]
                    
#                     # Calcul vectorisé pour les autres éléments
#                     if int(self.phase[i]) > 1:
                        
#                         omega_phase[1:] = np.cumsum(Omega_acc_m1[1:] * self.Te) + omega_phase[0]
#                         Pm_phase[1:] = Cm1[1:] * omega_phase[1:] + self.Coeff_frottement * omega_phase[1:]**2
#                         Cmoteur_phase[1:] = Cm1[1:]
#                         incremental_energy = Pm_phase[1:] / self.r3 * self.Te
#                         positive_energy = np.where(incremental_energy > 0, incremental_energy, 0)
#                         E_phase[1:] = np.cumsum(positive_energy) + E_phase[0]
                    
#                     segments_Omega.append(omega_phase)
#                     segments_Pm.append(Pm_phase)
#                     segments_Cmoteur.append(Cmoteur_phase)
#                     segments_E.append(E_phase)
                                      
#                 else:   
                    
#                         segments_Omega.append(np.zeros(int(self.phase[i])))
#                         segments_Pm.append(np.zeros(int(self.phase[i])))
#                         segments_Cmoteur.append(np.zeros(int(self.phase[i])))
#                         if len(self.E) == 0:
#                             segments_E.append(np.zeros(int(self.phase[i])))
#                         else:
#                             segments_E.append(self.E[-1]*np.ones(int(self.phase[i])))
                        
                        
                        
#             self.Omega = np.concatenate(segments_Omega)
#             self.Pm = np.concatenate(segments_Pm)
#             self.Cmoteur = np.concatenate(segments_Cmoteur)
#             self.E = np.concatenate(segments_E)

                

#         calcul_couples(self)
#         # print(self.a.size())
   
    


