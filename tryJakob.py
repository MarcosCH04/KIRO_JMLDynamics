from __future__ import annotations

from pathlib import Path
from typing import Union
from gurobipy import Model, GRB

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

def readDataFromInstance(instance: pd.DataFrame) -> None:
    pass
def readDataFromVehicles(vehicles: pd.DataFrame) -> None:
    pass
    
def solveUsingGurobi():
    # Modell erstellen
    model = Model("simple_lp")
    data = load_instance_data(1)

    instance_data = readDataFromInstance()
    vehicle_data = readDataFromVehicles()

    # Variablen
    x = model.addVar(lb=0, name="x")  # lb = lower bound
    y = model.addVar(lb=0, name="y")

    # Zielfunktion 
    sumOverCosts = 0
    R = 10 # should be number routes
    for r in range(R):
        sumOverCosts += cost_rental(r), cost_fuel(r), cost_radius(r)
    model.setObjective(3*x + 5*y, GRB.MINIMIZE)

    # Nebenbedingungen
    model.addConstr(2*x + y <= 8, "c1")
    model.addConstr(x + 2*y <= 6, "c2")

    # Optimierung starten
    model.optimize()

    # Ergebnisse
    if model.status == GRB.OPTIMAL:
        print(f"Optimale Lösung: x={x.X}, y={y.X}")
        print(f"Optimaler Zielfunktionswert: {model.objVal}")



if __name__ == "__main__":
    # data = load_instance_data(1)
    # print(f"Loaded instance rows: {len(data['instance'])}")
    # print(f"Loaded vehicle families: {len(data['vehicles'])}")

    testGurobi()


