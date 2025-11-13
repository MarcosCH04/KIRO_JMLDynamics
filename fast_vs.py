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

def manh_dist(i,j,D_manh):
    return D_manh[i,j]

def eucl_dist(i,j,D_eucl):
    return D_eucl[i,j]

def travel_time(i,j,t,vehicule, travel_time_cache, D_manh, df_points):
    key = (i,j,int(t/60)*60,vehicule['family'])
    if key in travel_time_cache:
        return travel_time_cache[key]
    tau_f = manh_dist(i,j,D_manh)/vehicule['speed'] + vehicule['parking_time']
    alpha = [vehicule[f'fourier_cos_{k}'] for k in range(4)]
    beta  = [vehicule[f'fourier_sin_{k}'] for k in range(4)]
    result = tau_f*gamma_f(t,alpha,beta)
    travel_time_cache[key] = result
    return result

# ----------------- COSTE SIN RENTAL PARA OPTIMIZACION -----------------
def cost_route_incremental(parcours, df_points, vehicule, D_manh, D_eucl):
    # Solo fuel_cost + radius_cost, sin rental_cost
    cost = vehicule['fuel_cost'] * sum([manh_dist(parcours[k],parcours[k+1],D_manh) for k in range(len(parcours)-1)])
    cost += vehicule['radius_cost'] * 0.25 * max([eucl_dist(parcours[i],parcours[j],D_eucl) for i in range(len(parcours)) for j in range(len(parcours))])
    return cost

def total_route_cost(route, df_points, vehicule, D_manh, D_eucl):
    # Coste final incluyendo rental
    return vehicule['rental_cost'] + cost_route_incremental(route['parcours'], df_points, vehicule, D_manh, D_eucl)

# ----------------- HEURÍSTICO INICIAL -----------------
def build_initial_routes(df_points, df_vehicles, D_manh, D_eucl):
    unserved = set(df_points['id'].tolist()) - {0}
    routes=[]
    vehicle_types = df_vehicles.to_dict(orient='records')
    travel_time_cache = {}
    while unserved:
        progress=False
        for veh in vehicle_types:
            route = {'parcours':[0,0]}
            capacity = veh['max_capacity']
            while True:
                best_cust=None
                min_window_start = float('inf')
                for cust in unserved:
                    ws = df_points.loc[cust,'window_start']
                    if ws<min_window_start:
                        best_cust=cust
                        min_window_start=ws
                if best_cust is None:
                    break
                load = sum([df_points.loc[n,'order_weight'] for n in route['parcours'] if n!=0]) + df_points.loc[best_cust,'order_weight']
                if load>capacity:
                    break
                t=0
                feasible=True
                parcours_temp = route['parcours'][:-1]+[best_cust,0]
                for idx in range(len(parcours_temp)-1):
                    cur = parcours_temp[idx]
                    nxt = parcours_temp[idx+1]
                    if cur!=0:
                        ws = df_points.loc[cur,'window_start']
                        we = df_points.loc[cur,'window_end']
                        dur = df_points.loc[cur,'delivery_duration']
                        if t<ws: t=ws
                        if t>we: feasible=False; break
                        t+=dur
                    t+=travel_time(cur,nxt,t,veh,travel_time_cache,D_manh,df_points)
                if not feasible:
                    break
                route['parcours'] = parcours_temp
                unserved.remove(best_cust)
                progress=True
            if len(route['parcours'])>2:
                route['vehicule']=veh['family']
                route['cost'] = total_route_cost(route, df_points, veh, D_manh, D_eucl)
                routes.append(route)
        if not progress:
            print('No se pudieron asignar algunos clientes:',unserved)
            break
    return routes, travel_time_cache

# ----------------- 2-OPT LOCAL CON COSTE REAL Y SIN RENTAL -----------------
def two_opt_route(route, vehicule, df_points, D_manh, D_eucl, travel_time_cache, max_iter=50):
    parcours = route['parcours']
    old_cost = cost_route_incremental(parcours, df_points, vehicule, D_manh, D_eucl)
    for it in range(max_iter):
        improved = False
        n = len(parcours)
        for i in range(1,n-2):
            for j in range(i+1,n-1):
                new_parcours = parcours[:i]+parcours[i:j+1][::-1]+parcours[j+1:]
                t=0
                feasible=True
                for idx in range(len(new_parcours)-1):
                    cur=new_parcours[idx]
                    nxt=new_parcours[idx+1]
                    if cur!=0:
                        ws = df_points.loc[cur,'window_start']
                        we = df_points.loc[cur,'window_end']
                        dur = df_points.loc[cur,'delivery_duration']
                        if t<ws: t=ws
                        if t>we: feasible=False; break
                        t+=dur
                    t+=travel_time(cur,nxt,t,vehicule,travel_time_cache,D_manh,df_points)
                if not feasible: continue
                new_cost = cost_route_incremental(new_parcours, df_points, vehicule, D_manh, D_eucl)
                if new_cost<old_cost:
                    parcours = new_parcours
                    old_cost = new_cost
                    improved = True
        if not improved: break
    route['parcours']=parcours
    route['cost'] = total_route_cost(route, df_points, vehicule, D_manh, D_eucl)
    return route

# ----------------- RELOCATIONS ENTRE RUTAS CON COSTE REAL -----------------
def relocate_between_routes(routes, df_points, df_vehicles, travel_time_cache, D_manh, D_eucl, max_iter=100):
    for it in range(max_iter):
        improved = False
        for i in range(len(routes)):
            for j in range(len(routes)):
                if i==j: continue
                r1 = routes[i]
                r2 = routes[j]
                veh1 = df_vehicles.loc[df_vehicles['family']==r1['vehicule']].iloc[0]
                veh2 = df_vehicles.loc[df_vehicles['family']==r2['vehicule']].iloc[0]
                for idx, c1 in enumerate(r1['parcours'][1:-1],1):
                    for pos in range(1,len(r2['parcours'])):
                        new_r2 = r2['parcours'][:pos]+[c1]+r2['parcours'][pos:]
                        load2 = sum([df_points.loc[n,'order_weight'] for n in new_r2 if n!=0])
                        if load2>veh2['max_capacity']: continue
                        t=0
                        feasible=True
                        for k in range(len(new_r2)-1):
                            cur=new_r2[k]
                            nxt=new_r2[k+1]
                            if cur!=0:
                                ws = df_points.loc[cur,'window_start']
                                we = df_points.loc[cur,'window_end']
                                dur = df_points.loc[cur,'delivery_duration']
                                if t<ws: t=ws
                                if t>we: feasible=False; break
                                t+=dur
                            t+=travel_time(cur,nxt, t, veh2, travel_time_cache, D_manh, df_points)
                        if not feasible: continue
                        new_r1 = r1['parcours'][:idx]+r1['parcours'][idx+1:]
                        t=0
                        feasible=True
                        for k in range(len(new_r1)-1):
                            cur=new_r1[k]
                            nxt=new_r1[k+1]
                            if cur!=0:
                                ws = df_points.loc[cur,'window_start']
                                we = df_points.loc[cur,'window_end']
                                dur = df_points.loc[cur,'delivery_duration']
                                if t<ws: t=ws
                                if t>we: feasible=False; break
                                t+=dur
                            t+=travel_time(cur,nxt, t, veh1, travel_time_cache, D_manh, df_points)
                        if not feasible: continue
                        old_cost = cost_route_incremental(r1['parcours'], df_points, veh1, D_manh, D_eucl) + \
                                   cost_route_incremental(r2['parcours'], df_points, veh2, D_manh, D_eucl)
                        new_cost = cost_route_incremental(new_r1, df_points, veh1, D_manh, D_eucl) + \
                                   cost_route_incremental(new_r2, df_points, veh2, D_manh, D_eucl)
                        if new_cost<old_cost:
                            r1['parcours']=new_r1
                            r1['cost']=total_route_cost(r1, df_points, veh1, D_manh, D_eucl)
                            r2['parcours']=new_r2
                            r2['cost']=total_route_cost(r2, df_points, veh2, D_manh, D_eucl)
                            improved=True
                            break
                    if improved: break
                if improved: break
            if improved: break
        if not improved: break
    return routes

# ----------------- FUNCIONES BASE -----------------
def gamma_f(t, alpha, beta):
    omega = 2*np.pi/86400  # s^-1
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])

def sphe_to_cart(theta1,phi1,theta2,phi2,phi0):
    RHO = 6.371e6  # m
    dx = RHO*2*np.pi/360*(theta2 - theta1)*math.cos(math.radians(phi0))
    dy = RHO*2*np.pi/360*(phi2 - phi1)
    return dx, dy

def manh_dist(i,j,D_manh):
    return D_manh[i,j]

def eucl_dist(i,j,D_eucl):
    return D_eucl[i,j]

def travel_time(i,j,t,vehicule, travel_time_cache, D_manh, df_points):
    key = (i,j,int(t/60)*60,vehicule['family'])
    if key in travel_time_cache:
        return travel_time_cache[key]
    tau_f = manh_dist(i,j,D_manh)/vehicule['speed'] + vehicule['parking_time']
    alpha = [vehicule[f'fourier_cos_{k}'] for k in range(4)]
    beta  = [vehicule[f'fourier_sin_{k}'] for k in range(4)]
    result = tau_f*gamma_f(t,alpha,beta)
    travel_time_cache[key] = result
    return result

def cost_route(route,df_points,vehicule,D_manh,D_eucl):
    parcours = route['parcours']
    cost = vehicule['rental_cost']
    cost += vehicule['fuel_cost'] * sum([manh_dist(parcours[k],parcours[k+1],D_manh) for k in range(len(parcours)-1)])
    cost += vehicule['radius_cost'] * 0.25 * max([eucl_dist(parcours[i],parcours[j],D_eucl) for i in range(len(parcours)) for j in range(len(parcours))])
    return cost

# ----------------- HEURÍSTICO INICIAL -----------------
def build_initial_routes(df_points, df_vehicles, D_manh, D_eucl):
    unserved = set(df_points['id'].tolist()) - {0}
    routes=[]
    vehicle_types = df_vehicles.to_dict(orient='records')
    travel_time_cache = {}
    while unserved:
        progress=False
        for veh in vehicle_types:
            route = {'parcours':[0,0]}
            capacity = veh['max_capacity']
            while True:
                best_cust=None
                min_window_start = float('inf')
                for cust in unserved:
                    ws = df_points.loc[cust,'window_start']
                    if ws<min_window_start:
                        best_cust=cust
                        min_window_start=ws
                if best_cust is None:
                    break
                # simple append if feasible
                load = sum([df_points.loc[n,'order_weight'] for n in route['parcours'] if n!=0]) + df_points.loc[best_cust,'order_weight']
                if load>capacity:
                    break
                # simulate time
                t=0
                feasible=True
                parcours_temp = route['parcours'][:-1]+[best_cust,0]
                for idx in range(len(parcours_temp)-1):
                    cur = parcours_temp[idx]
                    nxt = parcours_temp[idx+1]
                    if cur!=0:
                        ws = df_points.loc[cur,'window_start']
                        we = df_points.loc[cur,'window_end']
                        dur = df_points.loc[cur,'delivery_duration']
                        if t<ws: t=ws
                        if t>we: feasible=False; break
                        t+=dur
                    t+=travel_time(cur,nxt,t,veh,travel_time_cache,D_manh,df_points)
                if not feasible:
                    break
                route['parcours'] = parcours_temp
                unserved.remove(best_cust)
                progress=True
            if len(route['parcours'])>2:
                route['vehicule']=veh['family']
                route['cost']=cost_route(route,df_points,veh,D_manh,D_eucl)
                routes.append(route)
        if not progress:
            print('No se pudieron asignar algunos clientes:',unserved)
            break
    return routes, travel_time_cache

# ----------------- RELOCATIONS ENTRE RUTAS -----------------
def relocate_between_routes(routes,df_points,travel_time_cache,D_manh,D_eucl,max_iter=100):
    for it in range(max_iter):
        improved=False
        for i in range(len(routes)):
            for j in range(len(routes)):
                if i==j: continue
                r1 = routes[i]
                r2 = routes[j]
                veh1 = r1['vehicule']
                veh2 = r2['vehicule']
                for idx, c1 in enumerate(r1['parcours'][1:-1],1):
                    # try insertion in r2
                    for pos in range(1,len(r2['parcours'])):
                        new_r2 = r2['parcours'][:pos]+[c1]+r2['parcours'][pos:]
                        load2 = sum([df_points.loc[n,'order_weight'] for n in new_r2 if n!=0])
                        veh2_capacity = df_vehicles.loc[df_vehicles['family']==veh2,'max_capacity'].values[0]
                        if load2>veh2_capacity: continue
                        # simulate times for r2
                        t=0
                        feasible=True
                        for k in range(len(new_r2)-1):
                            cur=new_r2[k]
                            nxt=new_r2[k+1]
                            if cur!=0:
                                ws = df_points.loc[cur,'window_start']
                                we = df_points.loc[cur,'window_end']
                                dur = df_points.loc[cur,'delivery_duration']
                                if t<ws: t=ws
                                if t>we: feasible=False; break
                                t+=dur
                            t+=travel_time(cur,nxt, t, df_vehicles.loc[df_vehicles['family']==veh2].iloc[0], travel_time_cache, D_manh, df_points)
                        if not feasible: continue
                        # simulate r1 without c1
                        new_r1 = r1['parcours'][:idx]+r1['parcours'][idx+1:]
                        t=0
                        feasible=True
                        for k in range(len(new_r1)-1):
                            cur=new_r1[k]
                            nxt=new_r1[k+1]
                            if cur!=0:
                                ws = df_points.loc[cur,'window_start']
                                we = df_points.loc[cur,'window_end']
                                dur = df_points.loc[cur,'delivery_duration']
                                if t<ws: t=ws
                                if t>we: feasible=False; break
                                t+=dur
                            t+=travel_time(cur,nxt, t, df_vehicles.loc[df_vehicles['family']==veh1].iloc[0], travel_time_cache, D_manh, df_points)
                        if not feasible: continue
                        # check cost improvement
                        old_cost = r1['cost']+r2['cost']
                        new_cost = cost_route({'parcours':new_r1},df_points,df_vehicles.loc[df_vehicles['family']==veh1].iloc[0],D_manh,D_eucl) + \
                                   cost_route({'parcours':new_r2},df_points,df_vehicles.loc[df_vehicles['family']==veh2].iloc[0],D_manh,D_eucl)
                        if new_cost<old_cost:
                            r1['parcours']=new_r1
                            r1['cost']=cost_route({'parcours':new_r1},df_points,df_vehicles.loc[df_vehicles['family']==veh1].iloc[0],D_manh,D_eucl)
                            r2['parcours']=new_r2
                            r2['cost']=cost_route({'parcours':new_r2},df_points,df_vehicles.loc[df_vehicles['family']==veh2].iloc[0],D_manh,D_eucl)


                            improved=True
                            break
                    if improved: break
                if improved: break
            if improved: break
        if not improved: break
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
    for kk in range(10,11):
        df_points=pd.read_csv(f'./instances/instance_10.csv')
        df_vehicles=pd.read_csv('./instances/vehicles.csv')

        n_points = len(df_points)
        D_manh = np.zeros((n_points,n_points))
        D_eucl = np.zeros((n_points,n_points))
        for i in range(n_points):
            for j in range(n_points):
                D_manh[i,j] = 6.371e6*2*np.pi/360*(abs(df_points.loc[i,'longitude']-df_points.loc[j,'longitude'])*math.cos(math.radians(df_points.loc[0,'latitude'])) + abs(df_points.loc[i,'latitude']-df_points.loc[j,'latitude']))
                dx,dy = sphe_to_cart(df_points.loc[i,'longitude'],df_points.loc[i,'latitude'],df_points.loc[j,'longitude'],df_points.loc[j,'latitude'],df_points.loc[0,'latitude'])
                D_eucl[i,j] = math.hypot(dx,dy)

        routes, travel_time_cache = build_initial_routes(df_points, df_vehicles, D_manh, D_eucl)
        
        # Suponiendo que ya tienes:
        # - df_points: DataFrame con los clientes
        # - df_vehicles: DataFrame con los vehículos
        # - D_manh, D_eucl: matrices de distancia precomputadas
        # - route: diccionario de la ruta {'vehicule': family, 'parcours': [0, ..., 0]}
        cost_before = []
        for route in routes:
            veh = df_vehicles.loc[df_vehicles['family'] == route['vehicule']].iloc[0]

            # Calcular coste de la ruta
            cost_before.append(cost_route(route, df_points, veh, D_manh, D_eucl))
            print(f"Coste de la ruta {routes.index(route)}: {cost_before[-1]}")
        print(f'Costes base: {sum(cost_before)}')

        sol_csv(routes,f'./solutions/vs_routes_10.csv')
