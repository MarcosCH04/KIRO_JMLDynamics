import pandas as pd
import numpy as np
def load_instance(name_file):
    return pd.read_csv(name_file)

def gamma_f(t, alpha, beta):
    """
    alpha = [a0, a1, a2, a3], beta = [b0, b1, b2, b3].
    """
    omega = 2*np.pi
    return sum([alpha[i]*np.cos(i*omega*t) + beta[i]*np.sin(i*omega*t) for i in range(4)])