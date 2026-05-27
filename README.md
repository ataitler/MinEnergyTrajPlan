# MinEnergyTrajPlan

Python package translating the provided MATLAB code for minimum-energy trajectory computation
for a second-order nonlinear system with control saturation and velocity constraints.

## Install

From the folder containing this project:

```bash
pip install -r requirements.txt
pip install -e .
```

## Run demo

```bash
python -m MinEnergyTrajPlan_demo
```

Or:

```bash
python demo.py
```

## Usage

```python
from MinEnergyTrajPlan import compute_min_energy_trajectory

res = compute_min_energy_trajectory(
    k=0.05, a=1.0, V=20.0, U=10.0,
    X0=[0.0, 0.0], Xf=[20.0, 0.0],
    tf=5.0,
    plot=True,
)
print(res.cost, res.P)
```
