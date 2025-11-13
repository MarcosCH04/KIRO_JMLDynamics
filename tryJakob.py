from __future__ import annotations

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


def solveUsingGurobi(instance_id: Union[int, str] = 1, maxNumberVehicules = 10):
    """
    Beispielhaftes VRP-Modell, das für jede mögliche Kante (i,j) und jedes
    Fahrzeug eine Binärvariable anlegt und zusätzlich zählt, wie viele Kunden
    ein Fahrzeug beliefert.
    """
    model = Model("vrp_demo")

    raw_data = load_instance_data(instance_id)
    instance_df = raw_data["instance"]
    vehicles_df = raw_data["vehicles"]

    instance_data = readDataFromInstance(instance_df)
    vehicle_data = readDataFromVehicles(vehicles_df)

    n_nodes = instance_data["n_nodes"]
    node_indices = list(range(n_nodes))
    customer_indices = node_indices[1:]  # Index 0 = Depot

    vehicle_familys = vehicle_data["familys"]
    if vehicle_familys is None or len(vehicle_familys) == 0:
        vehicle_familys = list(range(vehicle_data["n_types"]))

    # variables exactly like in taks: 
    family_of_vehicle_used = {k: model.addVar(vtype=GRB.INTEGER, lb=0, ub=3, name=f"family_of_vehicle_used_{k}") for k in range(maxNumberVehicules)}

    number_of_orders_served = {k: model.addVar(vtype=GRB.INTEGER, lb=0, ub=n_nodes, name=f"number_of_orders_served_{k}") for k in range(maxNumberVehicules)}

    # Erstelle Listen mit Gurobi Variablen der Länge number_of_orders_served,
    # wobei der erste und der letzte Eintrag 0 sind und die anderen Variablen (1..n-2) in [1,10] liegen.
    sequences = {}
    for v in range(maxNumberVehicules):
        seq_len = int(number_of_orders_served[v])
        seq_vars = []
        seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=0, ub=0, name=f"sequence_{v}_0"))  # erster Eintrag ist 0
        for i in range(1, seq_len - 1):
            seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=1, ub=n_nodes, name=f"sequence_{v}_{i}"))
        seq_vars.append(model.addVar(vtype=GRB.INTEGER, lb=0, ub=0, name=f"sequence_{v}_{seq_len-1}"))  # letzter Eintrag ist 0
        sequences[v] = seq_vars

    # Constraints entsprechend sujet.pdf ("5 Contraintes")
    # Annahmen: 
    # - sequences[v] enthält die Route des Fahrzeugs v in Reihenfolge (erste und letzte sind 0=fiktives Depot)
    # - number_of_orders_served[v] = Länge der Tour von v (inklusive beider Depots/Zwischenkunden)
    # - family_of_vehicle_used[v] gibt die Fahrzeugfamilie an (0 = unbenutzt)

    # 5.1: Jeder Kunde (außer Depot) muss genau einmal bedient werden.
    if n_nodes > 1:
        for customer in customer_indices:
            model.addConstr(
                quicksum(
                    quicksum(1 for var in sequences[v][1:-1] if var.VarName.endswith(f"_{customer}"))
                    for v in range(maxNumberVehicules)
                ) == 1,
                name=f"customer_once_{customer}"
            )

    # 5.2: Kapazitäts-Constraint (Die Gesamtnachfrage einer Route darf die Kapazität nicht überschreiten)
    # Hier nur symbolisch, reale Implementierung benötigt Zugriff auf Ordermengen und Kapazität je Family
    for v in range(maxNumberVehicules):
        # order_weights = ...  # n_nodes-Liste mit Gewichten pro Kunden-Index (Depot hat Gewicht 0)
        # model.addConstr(
        #    quicksum(order_weights[ int(sequences[v][i].VarName.split("_")[-1]) ] for i in range(1, len(sequences[v])-1))
        #    <= max_capacities[ family_of_vehicle_used[v] ])
        pass

    # 5.3: Zeitfenster-Constraint (Lieferzeitfenster für alle besuchten Kunden, benötigt Zeitvariablen)
    # Anmerkung: erfordert weitere Variablen wie "arrival_time"
    # for v in range(maxNumberVehicules):
        # for position, seq_var in enumerate(sequences[v][1:-1]):
            # customer_idx = ... # extrahiere Index aus seq_var
            # model.addConstr(arrival_time[v, position] >= window_start[customer_idx])
            # model.addConstr(arrival_time[v, position] <= window_end[customer_idx])
    pass

    # 5.4: Jedes Fahrzeug (wenn verwendet) verwendet genau eine Familie (0 = nicht verwendet)
    for v in range(maxNumberVehicules):
        # family_of_vehicle_used[v] in [1, 2, ...] falls genutzt, 0 falls nicht
        # Dies ist durch die Variablendefinition (lb=0, ub=3) und Modellierung schon gegeben,
        # evtl. explizite Constraints, falls benötigt.
        pass

    # 5.5: Subtour-Eliminierung ("Ohne leere Schleifen"; durch Routenstruktur gegeben, ggf. MTZ- oder andere Subtour-Elim.-Constraints hinzufügen)
    # (Benötigt u-Variablen oder adäquate logische Formulierungen, nicht direkt aus sequences allein)
    pass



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

    # # 5.2 Conservation de flux
    # for v in range(max_vehicules):
    #     for h in nodes:
    #         model.addConstr(quicksum(x[i,h,v] for i in nodes if i!=h) ==
    #                     quicksum(x[h,j,v] for j in nodes if j!=h))

    # # 5.3 Départ/arrivée au dépôt
    # for v in range(max_vehicules):
    #     model.addConstr(quicksum(x[0,j,v] for j in clients) == y[v])
    #     model.addConstr(quicksum(x[i,0,v] for i in clients) == y[v])

    # # 5.4 Chaque véhicule utilise exactement une famille
    # for v in range(max_vehicules):
    #     model.addConstr(quicksum(fr[v,f] for f in range(num_fam)) == y[v])

    # # 5.5 Capacité
    # for v in range(max_vehicules):
    #     for i,j in [(i,j) for i in nodes for j in clients if i!=j]:
    #         model.addConstr(q[j,v] >= q[i,v] + df.loc[j,'order_weight'] - 1e5*(1-x[i,j,v]))
    #     model.addConstr(q[0,v] == 0)
    #     model.addConstrs(q[i,v] <= quicksum(fr[v,f]*vehicules_df.loc[f,'max_capacity'] for f in range(num_fam))
    #                 for i in clients)

    # # 5.6 Fenêtres temporelles
    # for v in range(max_vehicules):
    #     for i,j in [(i,j) for i in nodes for j in clients if i!=j]:
    #         model.addConstr(arrival[j,v] >= arrival[i,v] + quicksum(fr[v,f]*tau[i,j,f] for f in range(num_fam)) - 1e5*(1-x[i,j,v]))
    # for i in clients:
    #     for v in range(max_vehicules):
    #         model.addConstr(arrival[i,v] >= df.loc[i,'window_start'])
    #         model.addConstr(arrival[i,v] <= df.loc[i,'window_end'])


    # # Depot-Balance: Anzahl der Abfahrten vom Depot = Anzahl der Rückkehr zum Depot
    # for v in vehicle_familys:
    #     model.addConstr(
    #         quicksum(x[v, 0, j] for j in customer_indices)
    #         == quicksum(x[v, j, 0] for j in customer_indices),
    #         name=f"depot_balance_{v}",
    #     )

    # # Länge der Route pro Fahrzeug bestimmen
    # for v in vehicles:
    #     model.addConstr(
    #         route_length[v] == quicksum(visit[v, j] for j in customer_indices),
    #         name=f"route_length_{v}",
    #     )

    # Beispielhafte Zielfunktion: Minimiert Gesamtanzahl belieferten Kunden
    model.setObjective(
        quicksum(route_length[v] for v in vehicle_familys),
        sense=GRB.MINIMIZE,
    )

    model.optimize()

    if model.status == GRB.OPTIMAL: 
        print("Optimale Anzahl belieferten Kunden pro Fahrzeug:")
        for v in vehicle_familys:
            print(f"  Fahrzeug {v}: {route_length[v].X}")



if __name__ == "__main__":
    # data = load_instance_data(1)
    # print(f"Loaded instance rows: {len(data['instance'])}")
    # print(f"Loaded vehicle families: {len(data['vehicles'])}")

    testGurobi()
    # Beispiel: VRP-Setup mit Fahrzeug-Routen-Variablen
    solveUsingGurobi(1)


