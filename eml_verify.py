import warnings
warnings.filterwarnings("ignore")
from eml_tree import build_theta_ddot_tree, verify

tree = build_theta_ddot_tree()
params = {"M": 1.0, "m": 0.2, "l": 0.5, "g": 9.81, "b": 0.1}
cases = [
    {"theta":  0.10, "theta_dot":  0.50, "x_dot":  0.00, "F":  1.0},
    {"theta":  0.05, "theta_dot": -0.30, "x_dot":  0.10, "F": -2.0},
    {"theta":  0.20, "theta_dot":  0.10, "x_dot": -0.05, "F":  0.5},
    {"theta": -0.08, "theta_dot":  0.20, "x_dot":  0.03, "F": -1.0},
]
for i, case in enumerate(cases, 1):
    th = case["theta"]
    print(f"Case {i}: theta={th}")
    verify(tree, {**params, **case})
    print()
