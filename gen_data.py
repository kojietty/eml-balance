"""pendulum_data.csv を生成するスクリプト"""
import sys
sys.path.insert(0, '.')

import numpy as np
import os

# inverted_pendulum.py の関数だけインポート
from inverted_pendulum import run_simulation, export_csv, K_lqr

os.makedirs("outputs", exist_ok=True)
np.random.seed(42)

print("Generating pendulum data...")
all_t, all_s, all_f = [], [], []
init_conditions = [
    [0.0, 0.0,  0.08, 0.0],
    [0.2, 0.0, -0.08, 0.0],
    [0.0, 0.1,  0.05, 0.1],
    [0.0, 0.0,  0.12, 0.0],
]
t_offset = 0.0
for x0 in init_conditions:
    ti, si, fi = run_simulation(x0=x0, t_end=4.0, dt=0.02,
                                use_controller=True, noise_std=0.002)
    all_t.append(ti + t_offset)
    all_s.append(si)
    all_f.append(fi)
    t_offset += ti[-1] + 0.02

import numpy as np
t_all = np.concatenate(all_t)
s_all = np.concatenate(all_s)
f_all = np.concatenate(all_f)

export_csv(t_all, s_all, f_all, path="outputs/pendulum_data.csv")
print("Done.")
