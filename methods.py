import pandas as pd

def load_instance(name_file):
    return pd.read_csv(name_file)

print(load_instance('./instances/instance_01.csv'))