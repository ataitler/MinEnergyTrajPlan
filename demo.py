import numpy as np
from MinEnergyTrajPlan import compute_MinEnergyTrajectory, save_trajectory, visualize_ax

def main():
    res = compute_MinEnergyTrajectory(tf=10, Xf=np.array([20.0, 0.0]), c0=0.01)
    print("cost:", res.cost)
    print("samples:", len(res.t))
    # Example save:
    save_trajectory("trajectory.npz", t=res.t, x1=res.x1, x2=res.x2, u=res.u, cost=res.cost)
    visualize_ax(t=res.t, x1=res.x1, x2=res.x2, u=res.u, title="Minimum-energy trajectory", save_path="plot")


if __name__ == "__main__":
    main()

