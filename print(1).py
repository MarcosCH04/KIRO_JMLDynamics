import pandas as pd
import numpy as np
from gurobipy import Model, GRB, quicksum

# --- 0. Charger données
df = pd.read_csv("instance.csv")
vehicules_df = pd.read_csv("vehicules.csv")

clients = df.index[1:]  # tous sauf dépôt
nodes = df.index
max_vehicules = 5  # nombre de véhicules à modéliser
num_fam = len(vehicules_df)

# --- 1. Fonctions distances
def sphe_to_cart(theta1, phi1, theta2, phi2, phi0):
    RHO = 6.371*1e6
    dx = RHO*2*np.pi/360*(theta2 - theta1)
    dy = RHO*np.cos(2*np.pi/360*phi0)*2*np.pi/360*(phi2 - phi1)
    return dx, dy

def manh_dist(i,j):
    dx, dy = sphe_to_cart(df.loc[i,'longitude'], df.loc[i,'latitude'],
                          df.loc[j,'longitude'], df.loc[j,'latitude'],
                          df.loc[0,'latitude'])
    return abs(dx)+abs(dy)

def eucl_dist(i,j):
    dx, dy = sphe_to_cart(df.loc[i,'longitude'], df.loc[i,'latitude'],
                          df.loc[j,'longitude'], df.loc[j,'latitude'],
                          df.loc[0,'latitude'])
    return np.sqrt(dx**2 + dy**2)

def gamma_f(t, alpha, beta):
    omega = 2*np.pi/86400
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])

# --- 2. Pré-calcul travel_times pour chaque famille, t=0 approx
tau = np.zeros((len(nodes), len(nodes), num_fam))
for f in range(num_fam):
    veh = vehicules_df.iloc[f]
    alpha = [veh[f'fourier_cos_{k}'] for k in range(4)]
    beta  = [veh[f'fourier_sin_{k}'] for k in range(4)]
    for i in nodes:
        for j in nodes:
            if i != j:
                tau[i,j,f] = (manh_dist(i,j)/veh['speed'] + veh['parking_time'])*gamma_f(0, alpha, beta)

# --- 3. Pré-calcul max radius pour chaque famille et chaque subset de clients (simplifié)
# Pour MILP, on ne peut pas utiliser sqrt dans Gurobi → on approx après solution
radius_matrix = np.zeros((len(nodes), len(nodes), num_fam))
for f in range(num_fam):
    for i in nodes:
        for j in nodes:
            if i!=j:
                radius_matrix[i,j,f] = eucl_dist(i,j)

# --- 4. Modèle Gurobi
m = Model("KIRO_VRP")

# Variables
x = m.addVars(nodes, nodes, max_vehicules, vtype=GRB.BINARY, name="x")
y = m.addVars(max_vehicules, vtype=GRB.BINARY, name="y")
arrival = m.addVars(nodes, max_vehicules, lb=0, name="arrival")
q = m.addVars(nodes, max_vehicules, lb=0, name="q")
fr = m.addVars(max_vehicules, num_fam, vtype=GRB.BINARY, name="fr")

# --- 5. Contraintes

# 5.1 Chaque client exactement une fois
for i in clients:
    m.addConstr(quicksum(x[i,j,v] for j in nodes if j!=i for v in range(max_vehicules)) == 1)

# 5.2 Conservation de flux
for v in range(max_vehicules):
    for h in nodes:
        m.addConstr(quicksum(x[i,h,v] for i in nodes if i!=h) ==
                    quicksum(x[h,j,v] for j in nodes if j!=h))

# 5.3 Départ/arrivée au dépôt
for v in range(max_vehicules):
    m.addConstr(quicksum(x[0,j,v] for j in clients) == y[v])
    m.addConstr(quicksum(x[i,0,v] for i in clients) == y[v])

# 5.4 Chaque véhicule utilise exactement une famille
for v in range(max_vehicules):
    m.addConstr(quicksum(fr[v,f] for f in range(num_fam)) == y[v])

# 5.5 Capacité
for v in range(max_vehicules):
    for i,j in [(i,j) for i in nodes for j in clients if i!=j]:
        m.addConstr(q[j,v] >= q[i,v] + df.loc[j,'order_weight'] - 1e5*(1-x[i,j,v]))
    m.addConstr(q[0,v] == 0)
    m.addConstrs(q[i,v] <= quicksum(fr[v,f]*vehicules_df.loc[f,'max_capacity'] for f in range(num_fam))
                 for i in clients)

# 5.6 Fenêtres temporelles
for v in range(max_vehicules):
    for i,j in [(i,j) for i in nodes for j in clients if i!=j]:
        m.addConstr(arrival[j,v] >= arrival[i,v] + quicksum(fr[v,f]*tau[i,j,f] for f in range(num_fam)) - 1e5*(1-x[i,j,v]))
for i in clients:
    for v in range(max_vehicules):
        m.addConstr(arrival[i,v] >= df.loc[i,'window_start'])
        m.addConstr(arrival[i,v] <= df.loc[i,'window_end'])

# --- 6. Fonction objectif : rental + fuel + radius (approximation)
fuel_expr = quicksum(x[i,j,v]*quicksum(fr[v,f]*vehicules_df.loc[f,'fuel_cost'] for f in range(num_fam))*manh_dist(i,j)
                     for i in nodes for j in nodes if i!=j for v in range(max_vehicules))

rental_expr = quicksum(y[v]*quicksum(fr[v,f]*vehicules_df.loc[f,'rental_cost'] for f in range(num_fam))
                       for v in range(max_vehicules))

# radius_expr = pré-calculé après solution
m.setObjective(fuel_expr + rental_expr, GRB.MINIMIZE)

# --- 7. Résolution
m.Params.TimeLimit = 600  # 10 minutes
m.optimize()

# --- 8. Génération routes.csv
routes = []
for v in range(max_vehicules):
    if y[v].X > 0.5:
        f_choice = np.argmax([fr[v,f].X for f in range(num_fam)])
        parcours = [0]
        current = 0
        visited = set()
        while True:
            next_nodes = [j for j in nodes if j!=current and x[current,j,v].X > 0.5 and j not in visited]
            if not next_nodes:
                parcours.append(0)
                break
            nxt = next_nodes[0]
            parcours.append(nxt)
            visited.add(nxt)
            current = nxt
        routes.append({"vehicule": f_choice, "parcours": parcours})

with open("routes.csv","w") as f:
    max_len = max(len(r["parcours"])-2 for r in routes)
    for r in routes:
        row = [r["vehicule"]] + r["parcours"][1:-1]
        row += [""]*(max_len - len(r["parcours"][1:-1]))
        f.write(",".join(map(str,row))+"\n")
