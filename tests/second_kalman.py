import numpy as np
import matplotlib.pyplot as plt

f = 10
amp = 150
phi = np.pi/1.5

K = 0.05
T = 0.1
m = 1000
sigma = 20
end_time = 100.0
acc_time = 50
rng = np.random.default_rng()
hidden_time = 15
start_hide = 10
acc_force = 6000

A = np.array([[1, T],
              [0, 1]])

Q = np.array([[np.power(T, 4)/4,np.power(T, 3)/2],
              [np.power(T, 3)/2, np.power(T, 2)]])*sigma
R = np.array([[0.1]])


C = np.array([[1, 0]])
C2 = np.array([[0, 1]])

x0 = np.array([[0],
               [20]])
x0_hat = np.array([[0],
                   [0]])

P0 = np.array([[1, 0],
               [0, 1]])

t = np.linspace(start=0.0,stop=end_time, num=int(end_time/T))
u = np.concatenate((acc_force*np.ones((int(acc_time/T), 1)), np.zeros((int((end_time-acc_time)/T),1))), axis=0)
# u = amp * np.sin(2*np.pi*f*t + phi)
mask = np.ones((int(end_time/T), 1), dtype=int)
for i in range(0, int(hidden_time/T)):
    mask[int(start_hide/T)+i] = 0

y = []
v = []

y_hat = []
v_hat = []
P11 = []
P22 = []

x_m = x0_hat
P_m = P0
x_k = x0
for k in range(len(t)):
    # measurement update
    if mask[k]:
        y_k = C @ x_k + np.random.normal(0, R)
        K_k = P_m @ C.T @ np.linalg.inv(C @ P_m @ C.T + R)
        x_p = x_m + K_k @ (y_k - C @ x_m)
        P_p = P_m - K_k @ C @ P_m
    else:
        x_p = x_m
        P_p = P_m
    P11.append(P_p[0][0])
    P22.append(P_p[1][1])

    y.append(list(C @ x_k)[0])
    v.append(list(C2 @ x_k)[0])
    y_hat.append(list(C @ x_p)[0])
    v_hat.append(list(C2 @ x_p)[0])


    # Evolve real system
    x1_next = x_k[0] + T*x_k[1]
    x2_next = x_k[1] + T/m*u[k] - T/2 * K * np.power(x_k[1], 2)
    x_next = np.expand_dims(np.concatenate((x1_next, x2_next),axis=0), axis=1)

    # time update
    # x_m = A @ x_p + np.random.normal(0, Q)
    x_m = A @ x_p + rng.multivariate_normal(np.array([0,0]), Q, size=1).T
    P_m = A @ P_p @ A.T + Q

    x_k = x_next


fig, axs = plt.subplots(nrows=3, ncols=1, figsize=(10, 6))

upper = [(mean + var)[0] for mean, var in zip(y_hat, P11)]
lower = [(mean - var)[0] for mean, var in zip(y_hat, P11)]
axs[0].plot(t, y, color='blue')
axs[0].plot(t, y_hat, color='red')
axs[0].fill_between(t, lower, upper, alpha=0.3, color='red')
axs[0].set_title('Position')
axs[0].set_xlabel('time')
axs[0].set_ylabel('position')
axs[0].legend(["p", r'$\hat p$'])

upper = [(mean + var)[0] for mean, var in zip(v_hat, P22)]
lower = [(mean - var)[0] for mean, var in zip(v_hat, P22)]
axs[1].plot(t, v, color='blue')
axs[1].plot(t, v_hat, color='red')
axs[1].fill_between(t, lower, upper, alpha=0.3, color='red')
axs[1].set_title('velocity')
axs[1].set_xlabel('time')
axs[1].set_ylabel('velocity')
axs[1].legend(["v", r'$\hat v$'])

axs[2].plot(t, u, color='blue')
axs[2].set_title('acceleration')
axs[2].set_xlabel('time')
axs[2].set_ylabel('acceleration')
axs[2].legend(['u'])

plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap

plt.show()
