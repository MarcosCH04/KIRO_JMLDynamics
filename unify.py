import pandas as pd
import numpy as np
import math

# ----------------- FUNCIONES BASE -----------------
def gamma_f(t, alpha, beta):
    omega = 2*np.pi/86400  # s^-1
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])

def sphe_to_cart(theta1,phi1,theta2,phi2,phi0):
    RHO = 6.371e6  # m
    dx = RHO*2*np.pi/360*(theta2 - theta1)*math.cos(math.radians(phi0))
    dy = RHO*2*np.pi/360*(phi2 - phi1)
    return dx, dy

def manh_dist(i,j,df):
    theta1 = df.loc[i,'longitude']
    phi1 = df.loc[i,'latitude']
    theta2 = df.loc[j,'longitude']
    phi2 = df.loc[j,'latitude']
    phi0 = df.loc[0,'latitude']
    dx,dy = sphe_to_cart(theta1,phi1,theta2,phi2,phi0)
    return abs(dx)+abs(dy)

def eucl_dist(i,j,df):
    theta1 = df.loc[i,'longitude']
    phi1 = df.loc[i,'latitude']
    theta2 = df.loc[j,'longitude']
    phi2 = df.loc[j,'latitude']
    phi0 = df.loc[0,'latitude']
    dx,dy = sphe_to_cart(theta1,phi1,theta2,phi2,phi0)
    return math.hypot(dx,dy)

def travel_time(i,j,t,df,vehicule):
    tau_f = manh_dist(i,j,df)/vehicule['speed'] + vehicule['parking_time']  # seconds
    alpha = [vehicule[f'fourier_cos_{k}'] for k in range(4)]
    beta  = [vehicule[f'fourier_sin_{k}'] for k in range(4)]
    return tau_f*gamma_f(t,alpha,beta)

def cost_route(route,df,vehicule):
    cost = vehicule['rental_cost']
    cost += vehicule['fuel_cost'] * sum([manh_dist(route['parcours'][k],route['parcours'][k+1],df) for k in range(len(route['parcours'])-1)])
    cost += vehicule['radius_cost'] * 0.25 * max([eucl_dist(route['parcours'][i],route['parcours'][j],df) for i in range(len(route['parcours'])) for j in range(len(route['parcours']))])
    return cost

# ----------------- HEURÍSTICO GREEDY -----------------
def feasible_insertion(route, customer, df, vehicule, capacity):
    best_route = None
    best_cost = float('inf')
    route_nodes = route['parcours']
    for pos in range(1,len(route_nodes)):
        new_route_nodes = route_nodes[:pos]+[customer]+route_nodes[pos:]
        load = sum([df.loc[n,'order_weight'] for n in new_route_nodes if n!=0])
        if load>capacity:
            continue
        # simular tiempo con espera si necesario
        t=0
        feasible=True
        for idx in range(len(new_route_nodes)-1):
            cur = new_route_nodes[idx]
            nxt = new_route_nodes[idx+1]
            if cur!=0:
                ws = df.loc[cur,'window_start']
                we = df.loc[cur,'window_end']
                dur = df.loc[cur,'delivery_duration']
                if t<ws: t=ws
                if t>we: feasible=False; break
                t+=dur
            t+=travel_time(cur,nxt,t,df,vehicule)
        if not feasible:
            continue
        delta_cost = cost_route({'parcours':new_route_nodes},df,vehicule) - cost_route(route,df,vehicule)
        if delta_cost<best_cost:
            best_cost = delta_cost
            best_route = new_route_nodes
    return best_route

def build_routes(df_points, df_vehicles):
    unserved = set(df_points['id'].tolist())
    unserved.remove(0)
    routes=[]
    vehicle_types = df_vehicles.to_dict(orient='records')
    while unserved:
        progress=False
        for veh in vehicle_types:
            route={'parcours':[0,0]}
            capacity = veh['max_capacity']
            while True:
                best_cust=None
                best_new_route=None
                best_increase=float('inf')
                for cust in list(unserved):
                    new_route = feasible_insertion(route,cust,df_points,veh,capacity)
                    if new_route:
                        incr = cost_route({'parcours':new_route},df_points,veh)-cost_route(route,df_points,veh)
                        if incr<best_increase:
                            best_increase=incr
                            best_new_route=new_route
                            best_cust=cust
                if best_cust is None:
                    break
                route['parcours']=best_new_route
                unserved.remove(best_cust)
                progress=True
            if len(route['parcours'])>2:
                route['vehicule']=veh['family']
                route['cost']=cost_route(route,df_points,veh)
                routes.append(route)
        if not progress:
            print('No se pudieron asignar algunos clientes:',unserved)
            break
    return routes

# ----------------- EXPORT -----------------
def sol_csv(routes,filename):
    max_len=max([len(r['parcours'])-2 for r in routes])
    header='family,'+','.join([f'order_{i+1}' for i in range(max_len)])+'\n'
    with open(filename,'w') as f:
        f.write(header)
        for r in routes:
            trimmed=r['parcours'][1:-1]
            row=[r['vehicule']]+trimmed+['']*(max_len-len(trimmed))
            f.write(','.join(map(str,row))+'\n')

# ----------------- EJEMPLO USO -----------------
if __name__=='__main__':
    for i in range(10,11):
        if i == 10:
            st = '10'
        else:
            st = f'0{i}'
        df_pts=pd.read_csv(f'./instances/instance_{st}.csv')
        df_veh=pd.read_csv('./instances/vehicles.csv')

        # ajustar unidades si necesario (ventanas y duraciones ya en s, velocidad en m/s, parking_time en s)

        routes=build_routes(df_pts,df_veh)
        #sol_csv(routes,f'./solutions/routes_{st}.csv')
    df_points=pd.read_csv('./instances/instance_01.csv')
    df_vehicles=pd.read_csv('./instances/vehicles.csv')

    n_points = len(df_points)
    D_manh = np.zeros((n_points,n_points))
    D_eucl = np.zeros((n_points,n_points))
    for i in range(n_points):
        for j in range(n_points):
            D_manh[i,j] = 6.371e6*2*np.pi/360*(abs(df_points.loc[i,'longitude']-df_points.loc[j,'longitude'])*math.cos(math.radians(df_points.loc[0,'latitude'])) + abs(df_points.loc[i,'latitude']-df_points.loc[j,'latitude']))
            dx,dy = sphe_to_cart(df_points.loc[i,'longitude'],df_points.loc[i,'latitude'],df_points.loc[j,'longitude'],df_points.loc[j,'latitude'],df_points.loc[0,'latitude'])
            D_eucl[i,j] = math.hypot(dx,dy)

    cost_before=[]
    for route in routes:
        veh = df_vehicles.loc[df_vehicles['family'] == route['vehicule']].iloc[0]

        # Calcular coste de la ruta
        cost_before.append(cost_route(route, df_points, veh))
        print(f"Coste de la ruta {routes.index(route)}: {cost_before[-1]}")
    print(f'Costes base: {sum(cost_before)}')