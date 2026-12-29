# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 10:06:53 2024

@author: vincent-iori
"""

import numpy as np
import pandas as pd
import scipy.io

#Classe d'import
class Import_Missions_Elevateur:
    
    # Import du fichier de commande (excel pour les consignes et matlab pour les masses)
    def __init__(self, path_commande, path_elevator_stats, tempo):

        mat = scipy.io.loadmat(path_commande)
        self.masses=(mat["commande"][0,:]).astype(float)
        filepath=path_elevator_stats
        self.pas_etage=0.4
        dataFrame=pd.read_excel(filepath)

        self.elevateur=dataFrame[dataFrame.columns[2]][1:].to_numpy()
        self.niveau=dataFrame[dataFrame.columns[1]][1:].to_numpy()
        self.bac=dataFrame[dataFrame.columns[9:13]][1:].to_numpy()
        self.type_mission=dataFrame[dataFrame.columns[8]][1:].tolist()

        self.bac_size=np.size(self.bac[:,0])
        self.nb_emplacements_nacelle=4
        self.num_elevateur=1

    #Génération des consignes cinématiques pour chaque élévateur 
    def generator_consignes(self):
        
        bac_current=[]
        commande_list=[]
        masse_list=[]
        consigne=np.zeros(0)
        masse_current=np.zeros(0)
        masse_dep=np.zeros(0)
                    
        ind_m=0;
        # self.bac_size=30     
        
        for i in range(self.bac_size):
            # print(i)
            #Repère nouvel élévateur
            if self.type_mission[i]=="INIT" and i>0:
                
                if self.elevateur[i]!=self.elevateur[i-1]:
                    
                    self.num_elevateur +=1
                    commande_list.append(consigne)
                    masse_list.append(masse_dep)
                    consigne=np.zeros(0)
                    masse_dep=np.zeros(0)
                    
                else:
                        
                    consigne=np.append(consigne,self.pas_etage*(self.niveau[i]-1))
                    masse_dep=np.append(masse_dep,np.sum(masse_current))
            
            #Si prise : ajout de masses                    
            elif self.type_mission[i]=="PRISE":
                
                if len(consigne)==0:
                    
                    new_consigne=self.pas_etage*(self.niveau[i]-1)             
                    consigne=np.append(consigne,self.pas_etage*(self.niveau[i]-1))
                    masse_dep=np.append(masse_dep,np.sum(masse_current))
                      
                    for j in range(self.nb_emplacements_nacelle):
                                    
                        if pd.notna(self.bac[i,j]):
                            
                            bac_current.append(self.bac[i,j])
                            masse_current=np.append(masse_current,self.masses[ind_m])
                            ind_m+=1
                            
                else:
                    
                    new_consigne=self.pas_etage*(self.niveau[i]-1)
                    if new_consigne!=consigne[-1]:
                
                        consigne=np.append(consigne,self.pas_etage*(self.niveau[i]-1))
                        masse_dep=np.append(masse_dep,np.sum(masse_current))
                        
                    for j in range(self.nb_emplacements_nacelle):
                                    
                        if pd.notna(self.bac[i,j]):
                            
                            bac_current.append(self.bac[i,j])
                            masse_current=np.append(masse_current,self.masses[ind_m])
                            ind_m+=1
        
                                
            #Si dépose : retrait de masses    
            elif self.type_mission[i]=="DEPOSE":
                
                if len(consigne)==0:
                    
                    new_consigne=self.pas_etage*(self.niveau[i]-1)
                    consigne=np.append(consigne,self.pas_etage*(self.niveau[i]-1))
                    masse_dep=np.append(masse_dep,np.sum(masse_current))
                
                    for j in range(self.nb_emplacements_nacelle):
                        
                        if pd.notna(self.bac[i,j]):
                            
                            k=bac_current.index(self.bac[i,j])
                            bac_current.remove(self.bac[i,j])
                            masse_current=np.delete(masse_current,k)
                else:
                    
                    new_consigne=self.pas_etage*(self.niveau[i]-1)
                    if new_consigne!=consigne[-1]:
                
                        consigne=np.append(consigne,self.pas_etage*(self.niveau[i]-1))
                        masse_dep=np.append(masse_dep,np.sum(masse_current))
                
                    for j in range(self.nb_emplacements_nacelle):
                        
                        if pd.notna(self.bac[i,j]):
                            
                            k=bac_current.index(self.bac[i,j])
                            bac_current.remove(self.bac[i,j])
                            masse_current=np.delete(masse_current,k)          
                    
        #Ecriture consignes et masses associées pour les différents mouvements                
        commande_list.append(consigne)
        masse_list.append(masse_dep)
        
        return(commande_list, masse_list)
    