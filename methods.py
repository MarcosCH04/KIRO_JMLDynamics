import pandas as pd
import numpy as np

def load_instance(name_file):
    return pd.read_csv(name_file)

def load_vehicles():
    return pd.read_csv('./instances/vehicles.csv')

def gamma_f(t, alpha, beta):
    """
    alpha = [a0, a1, a2, a3], beta = [b0, b1, b2, b3].
    """
    omega = 2*np.pi/86400 # s^-1
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])

def sphe_to_cart(theta1,phi1,theta2,phi2,phi0):
    RHO = 6.371 * 10**6 # m
    dx = RHO*2*np.pi/360 * (phi2-phi1)
    dy = RHO*(np.cos(2*np.pi/360*phi0)) * 2*np.pi/360 * (theta2-theta1)
    return dx, dy

def manh_dist(i,j,df):
    """i,j indices of goals in df"""
    theta1 = df.loc[i,'longitude']
    phi1 = df.loc[i,'latitude']
    theta2 = df.loc[j,'longitude']
    phi2 = df.loc[j,'latitude']
    phi0 =df.loc[0,'latitude']
    dx,dy = sphe_to_cart(theta1,phi1,theta2,phi2,phi0)
    return abs(dx) + abs(dy)


def eucl_dist(i,j,df):
    """i,j indices of goals in df"""
    theta1 = df.loc[i,'longitude']
    phi1 = df.loc[i,'latitude']
    theta2 = df.loc[j,'longitude']
    phi2 = df.loc[j,'latitude']
    phi0 =df.loc[0,'latitude']
    dx,dy = sphe_to_cart(theta1,phi1,theta2,phi2,phi0)
    return np.sqrt(dx**2 + dy**2)


def time(i,j,t,df,vehicule):
    tau_f = manh_dist(i,j,df) / vehicule['speed'] + vehicule['parking_time'] # s
    alpha = [vehicule[f'fourier_cos_{i}'] for i in range(4)]
    beta  = [vehicule[f'fourier_sin_{i}'] for i in range(4)]
    return tau_f*gamma_f(t,alpha,beta)

# route = {vehicule:f_i, parcours:[0,i_1,...,0]}

def cost_route(route,df,vehicule):
    cost =0
    cost+= vehicule['rental_cost']
    cost+= vehicule['fuel_cost'] * sum([manh_dist(route['parcours'][k],route['parcours'][k+1],df) for k in range(len(route['parcours'])-1)])
    cost+= vehicule['radius_cost'] * 1/4 * max([eucl_dist(route['parcours'][i],route['parcours'][j],df) for i in range(len(route['parcours'])) for j in range(len(route['parcours']))])
    return cost


def sol_csv(routes,filename):
    with open(filename, "w") as f:
        f.write('family,' + ','.join([f'order_{i}' for i in range(1,max([len(r['parcours'])-1 for r in routes]))])+'\n')
        for entry in routes:
            trimmed = entry["parcours"][1:-1]
            row = [entry["vehicule"]] + trimmed
            
            f.write(f'{",".join(map(str, row))}\n')

        
