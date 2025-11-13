from __future__ import annotations
import numpy as np

from pathlib import Path
from typing import Union

from gurobipy import GRB, Model, quicksum

import pandas as pd

INSTANCES_DIR = Path(__file__).resolve().parent / "instances"

def load_instance_data(
    instance: Union[int, str],
    base_dir: Union[str, Path] = INSTANCES_DIR,
) -> dict[str, pd.DataFrame]:
    """
    Load the data for a specific delivery instance together with the vehicle
    families defined in the problem statement.

    Parameters
    ----------
    instance:
        Either the numerical index (e.g. 1 → `instance_01.csv`) or the filename
        of the instance CSV (with or without the `.csv` suffix).
    base_dir:
        Directory that contains the instance files and `vehicles.csv`. By
        default the `instances` folder next to this script is used.

    Returns
    -------
    dict
        Dictionary with two pandas DataFrames under the keys
        `instance` (customer requests including the depot) and `vehicles`
        (vehicle family specifications).
    """
    base_path = Path(base_dir)
    if instance is None:
        raise ValueError("An instance identifier (int or str) must be provided.")

    if isinstance(instance, int):
        instance_filename = f"instance_{instance:02d}.csv"
    else:
        instance_filename = str(instance)
        if not instance_filename.endswith(".csv"):
            instance_filename = f"{instance_filename}.csv"

    instance_path = base_path / instance_filename
    vehicles_path = base_path / "vehicles.csv"

    if not instance_path.is_file():
        raise FileNotFoundError(f"Instance file not found: {instance_path}")
    if not vehicles_path.is_file():
        raise FileNotFoundError(f"Vehicle data file not found: {vehicles_path}")

    instance_df = pd.read_csv(instance_path)
    vehicles_df = pd.read_csv(vehicles_path)

    return {
        "instance": instance_df,
        "vehicles": vehicles_df,
    }

def testGurobi():
    # Modell erstellen
    m = Model("simple_lp")

    # Variablen
    x = m.addVar(lb=0, name="x")  # lb = lower bound
    y = m.addVar(lb=0, name="y")

    # Zielfunktion
    m.setObjective(3*x + 5*y, GRB.MAXIMIZE)

    # Nebenbedingungen
    m.addConstr(2*x + y <= 8, "c1")
    m.addConstr(x + 2*y <= 6, "c2")

    # Optimierung starten
    m.optimize()

    # Ergebnisse
    if m.status == GRB.OPTIMAL:
        print(f"Optimale Lösung: x={x.X}, y={y.X}")
        print(f"Optimaler Zielfunktionswert: {m.objVal}")

def readDataFromInstance(instance: pd.DataFrame):
    """
    Extrahiere alle relevanten Daten aus dem Instanz-DataFrame.
    Gibt Dictionary mit den wichtigsten Listen/Dictionaries zurück.
    """
    # IDs der Orte (Depot und Kunden)
    ids = instance["id"].tolist()

    # Koordinaten
    latitudes = instance["latitude"].tolist()
    longitudes = instance["longitude"].tolist()

    # Gewichte der Bestellungen (kann NaN für das Depot sein → fülle ggf. mit 0)
    order_weights = instance["order_weight"].fillna(0).tolist()
    
    # Time Windows (Window start und -ende, ggf. für das Depot NaN → fülle mit 0)
    window_starts = instance["window_start"].fillna(0).tolist()
    window_ends = instance["window_end"].fillna(0).tolist()

    # Delivery Duration (bspw. Haltezeit/Lieferzeit am Kunden)
    delivery_durations = instance["delivery_duration"].fillna(0).tolist()

    # Macht Dictionary, das alles enthält
    data = {
        "ids": ids,
        "latitudes": latitudes,
        "longitudes": longitudes,
        "order_weights": order_weights,
        "window_starts": window_starts,
        "window_ends": window_ends,
        "delivery_durations": delivery_durations,
        "n_nodes": len(ids), # kann hilfreich sein
        "depot_id": ids[0] if len(ids) > 0 else None,
        "customer_ids": ids[1:],  # alle außer Depot
    }
    return data

def readDataFromVehicles(vehicles: pd.DataFrame):
    """
    Extrahiere alle relevanten Daten aus dem Vehicle-DataFrame.
    Gibt Dictionary mit den wichtigsten Listen/Dictionaries zurück.
    """
    # Fahrzeug-IDs
    familys = vehicles["family"].tolist()

    # Maximalgewichte, Volumen, Kosten, Geschwindigkeit, usw.
    max_capacities = vehicles["max_capacity"].tolist() if "max_capacity" in vehicles.columns else None
    rental_costs = vehicles["rental_cost"].tolist() if "rental_cost" in vehicles.columns else None
    fuel_costs = vehicles["fuel_cost"].tolist() if "fuel_cost" in vehicles.columns else None
    radius_costs = vehicles["radius_cost"].tolist() if "radius_cost" in vehicles.columns else None
    speeds = vehicles["speed"].tolist() if "speed" in vehicles.columns else None
    parking_times = vehicles["parking_time"].tolist() if "parking_time" in vehicles.columns else None

    # Fourier-Koeffizienten (z.B. fourier_cos_0, ..., fourier_sin_3)
    fourier_cos = []
    fourier_sin = []
    for i in range(4):
        cos_col = f'fourier_cos_{i}'
        sin_col = f'fourier_sin_{i}'
        if cos_col in vehicles.columns:
            fourier_cos.append(vehicles[cos_col].tolist())
        if sin_col in vehicles.columns:
            fourier_sin.append(vehicles[sin_col].tolist())

    # Macht Dictionary, das alles enthält
    data = {
        "familys": familys,
        "max_capacities": max_capacities,
        "rental_costs": rental_costs,
        "fuel_costs": fuel_costs,
        "radius_costs": radius_costs,
        "speeds": speeds,
        "parking_times": parking_times,
        "fourier_cos": fourier_cos,
        "fourier_sin": fourier_sin,
        "n_types": len(familys),
    }
    return data

# # vehicles = {k: model.addVar(vtype=GRB.INTEGER, lb=0, ub=3, name=f"y_{k}") for k in range(maxNumberVehicules)}
#     # if y == 0 => unnused, else used and number is family   

#     # variables for all places: 
#     x = {}
#     for i in node_indices:
#         for j in node_indices:
#             if i == j:
#                 continue
#             x[i, j] = model.addVar(vtype=GRB.INTEGER, lb=0, ub=maxNumberVehicules + 1, name=f"x_{i}_{j}")
#     # x: number by which vehicle this route is taken, maxNumVehicules+1 if not taken


raw_data = load_instance_data(1)
instance_df = raw_data["instance"]
vehicles_df = raw_data["vehicles"]

def sphe_to_cart(theta1, phi1, theta2, phi2, phi0):
    RHO = 6.371*1e6
    dx = RHO*2*np.pi/360*(theta2 - theta1)
    dy = RHO*np.cos(2*np.pi/360*phi0)*2*np.pi/360*(phi2 - phi1)
    return dx, dy

def manh_dist(i,j):
    dx, dy = sphe_to_cart(instance_df.loc[i,'longitude'], instance_df.loc[i,'latitude'],
                          instance_df.loc[j,'longitude'], instance_df.loc[j,'latitude'],
                          instance_df.loc[0,'latitude'])
    return abs(dx)+abs(dy)

def eucl_dist(i,j):
    dx, dy = sphe_to_cart(instance_df.loc[i,'longitude'], instance_df.loc[i,'latitude'],
                          instance_df.loc[j,'longitude'], instance_df.loc[j,'latitude'],
                          instance_df.loc[0,'latitude'])
    return np.sqrt(dx**2 + dy**2)

def gamma_f(t, alpha, beta):
    omega = 2*np.pi/86400
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])


def solveUsingGurobi(instance_id: Union[int, str] = 1, maxNumberVehicules = 10):
    """
    Beispielhaftes VRP-Modell, das für jede mögliche Kante (i,j) und jedes
    Fahrzeug eine Binärvariable anlegt und zusätzlich zählt, wie viele Kunden
    ein Fahrzeug beliefert.
    """
    model = Model("vrp_demo")



    instance_data = readDataFromInstance(instance_df)
    vehicle_data = readDataFromVehicles(vehicles_df)

    n_nodes = instance_data["n_nodes"]
    node_indices = list(range(n_nodes))
    customer_indices = node_indices[1:]  # Index 0 = Depot

    vehicle_familys = vehicle_data["familys"]
    if vehicle_familys is None or len(vehicle_familys) == 0:
        vehicle_familys = list(range(vehicle_data["n_types"]))


    # --- 2. Pré-calcul travel_times pour chaque famille, t=0 approx
    tau = np.zeros(n_nodes, n_nodes, num_fam)
    for f in range(num_fam):
        veh = vehicles_df.iloc[f]
        alpha = [veh[f'fourier_cos_{k}'] for k in range(4)]
        beta  = [veh[f'fourier_sin_{k}'] for k in range(4)]
        for i in n_nodes:
            for j in n_nodes:
                if i != j:
                    tau[i,j,f] = (manh_dist(i,j)/veh['speed'] + veh['parking_time'])*gamma_f(0, alpha, beta)

                    
                    
    # variables exactly like in taks: 
    family_of_vehicle_used = {k: model.addVar(vtype=GRB.INTEGER, lb=0, ub=3, name=f"family_of_vehicle_used_{k}") for k in range(maxNumberVehicules)}

    number_of_orders_served = {k: model.addVar(vtype=GRB.INTEGER, lb=0, ub=n_nodes, name=f"number_of_orders_served_{k}") for k in range(maxNumberVehicules)}

    # Erstelle Listen mit Gurobi Variablen der Länge number_of_orders_served,
    # wobei der erste und der letzte Eintrag 0 sind und die anderen Variablen (1..n-2) in [1,10] liegen.
    sequences = {}
    for v in range(maxNumberVehicules):
        seq_len = int(number_of_orders_served[v])
        # Start mit minimal sinnvollem Wert (möglichst nah an number_of_orders_served)
        seq_vars = []
        seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=0, ub=0, name=f"sequence_{v}_0"))  # erster Eintrag ist 0
        for i in range(1, seq_len - 1):
            seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=1, ub=n_nodes, name=f"sequence_{v}_{i}"))
        seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=0, ub=0, name=f"sequence_{v}_{seq_len-1}"))  # letzter Eintrag ist 0
        sequences[v] = seq_vars

    arrival = model.addVars(n_nodes, maxNumberVehicules, lb=0, name="arrival")
    q = model.addVars(n_nodes, maxNumberVehicules, lb=0, name="q")
    fr = model.addVars(maxNumberVehicules, num_fam, vtype=GRB.BINARY, name="fr")

    # constraint1: each order belongs to exactly one route

    # 5.1 Chaque client exactement une fois
    for i in customer_indices:
        # Jede Order (i) darf genau in einer Route (genau ein Fahrzeug bedient sie)
        model.addConstr(
            quicksum(
                sequences[i, j, v]
                for v in range(maxNumberVehicules)
                for j in node_indices
                if j != i
            ) == 1,
            name=f"order_{i}_in_one_route"
        )

    # 5.2 Conservation de flux
    for v in range(maxNumberVehicules):
        for h in n_nodes:
            model.addConstr(quicksum(sequences[i,h,v] for i in n_nodes if i!=h) ==
                        quicksum(sequences[h,j,v] for j in n_nodes if j!=h))

    # 5.3 Départ/arrivée au dépôt
    for v in range(maxNumberVehicules):
        model.addConstr(quicksum(sequences[0,j,v] for j in customer_indices) == y[v])
        model.addConstr(quicksum(sequences[i,0,v] for i in customer_indices) == y[v])

    num_fam = 3
    # 5.4 Chaque véhicule utilise exactement une famille
    for v in range(maxNumberVehicules):
        model.addConstr(quicksum(fr[v,f] for f in range(num_fam)) == y[v])

    # 5.5 Capacité
    for v in range(maxNumberVehicules):
        for i,j in [(i,j) for i in n_nodes for j in customer_indices if i!=j]:
            model.addConstr(q[j,v] >= q[i,v] + instance_df.loc[j,'order_weight'] - 1e5*(1-x[i,j,v]))
        model.addConstr(q[0,v] == 0)
        model.addConstrs(q[i,v] <= quicksum(fr[v,f]*vehicles_df.loc[f,'max_capacity'] for f in range(num_fam))
                    for i in customer_indices)

    # 5.6 Fenêtres temporelles
    for v in range(maxNumberVehicules):
        for i,j in [(i,j) for i in n_nodes for j in customer_indices if i!=j]:
            model.addConstr(arrival[j,v] >= arrival[i,v] + quicksum(fr[v,f]*tau[i,j,f] for f in range(num_fam)) - 1e5*(1-sequences[i,j,v]))
    for i in customer_indices:
        for v in range(maxNumberVehicules):
            model.addConstr(arrival[i,v] >= instance_df.loc[i,'window_start'])
            model.addConstr(arrival[i,v] <= instance_df.loc[i,'window_end'])


    # Depot-Balance: Anzahl der Abfahrten vom Depot = Anzahl der Rückkehr zum Depot
    for v in vehicle_familys:
        model.addConstr(
            quicksum(sequences[v, 0, j] for j in customer_indices)
            == quicksum(sequences[v, j, 0] for j in customer_indices),
            name=f"depot_balance_{v}",
        )


    
    # --- 6. Fonction objectif : rental + fuel + radius (approximation)
    fuel_expr = quicksum(sequences[i,j,v]*quicksum(fr[v,f]*vehicles_df.loc[f,'fuel_cost'] for f in range(num_fam))*manh_dist(i,j)
                        for i in n_nodes for j in n_nodes if i!=j for v in range(maxNumberVehicules))

    rental_expr = quicksum(family_of_vehicle_used[v]*quicksum(fr[v,f]*vehicles_df.loc[f,'rental_cost'] for f in range(num_fam))
                        for v in range(maxNumberVehicules))

    # radius_expr = pré-calculé après solution
    model.setObjective(fuel_expr + rental_expr, GRB.MINIMIZE)

    # --- 7. Résolution
    model.Params.TimeLimit = 600  # 10 minutes
    model.optimize()

    # --- 8. Génération routes.csv
    routes = []
    for v in range(maxNumberVehicules):
        if family_of_vehicle_used[v].X > 0.5:
            f_choice = np.argmax([fr[v,f].X for f in range(num_fam)])
            parcours = [0]
            current = 0
            visited = set()
            while True:
                next_nodes = [j for j in n_nodes if j!=current and sequences[current,j,v].X > 0.5 and j not in visited]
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


    # # Beispielhafte Zielfunktion: Minimiert Gesamtanzahl belieferten Kunden
    # model.setObjective(
    #     quicksum(route_length[v] for v in vehicle_familys),
    #     sense=GRB.MINIMIZE,
    # )

    # model.optimize()

    # if model.status == GRB.OPTIMAL:
    #     print("Optimale Anzahl belieferten Kunden pro Fahrzeug:")
    #     for v in vehicle_familys:
    #         print(f"  Fahrzeug {v}: {route_length[v].X}")



if __name__ == "__main__":
    # data = load_instance_data(1)
    # print(f"Loaded instance rows: {len(data['instance'])}")
    # print(f"Loaded vehicle families: {len(data['vehicles'])}")

    # testGurobi()
    # Beispiel: VRP-Setup mit Fahrzeug-Routen-Variablen
    solveUsingGurobi(1)


