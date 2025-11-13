from methods import *

instance = load_instance('./instances/instance_01.csv')  

R = [{"vehicule":1,"parcours":[0,i,0]} for i in range(1,len(instance))]

sol_csv(R,'solution1.csv')
