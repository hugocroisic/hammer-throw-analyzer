import numpy as np
from scipy.interpolate import CubicSpline

t = np.array([0, 1, 2, 5], dtype=np.float32)
x = np.array([0, 1, 0, 2], dtype=np.float32)

cs = CubicSpline(t, x, bc_type="natural")
t_all = np.arange(0, 6)
x_all = cs(t_all)

print(x_all)
