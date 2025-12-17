import numpy as np

def r_square(y_true,y_predicted):
    x = np.subtract(y_predicted,y_true)
    return np.sum(x*x)
