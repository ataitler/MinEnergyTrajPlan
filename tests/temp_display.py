import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
import sys

T = 0.01
f = 200
end_time = 2.0
amp = 10
phi = np.pi/1.5

Q = np.array([[1, 0],
              [0, 1]])
R = np.array([[0.1]])

A = np.array([[1, T],
              [0, 1]])
B = np.array([[0],
              [T]])
C = np.array([[1, 0]])
C2 = np.array([[0, 1]])

L = np.array([[2],
              [3/4/T]])



x0 = np.array([[0],
               [25]])
x0_hat = np.array([[0],
                   [0]])

t = np.linspace(start=0.0,stop=end_time, num=int(end_time/T))

u = amp * np.sin(2*np.pi*f*t + phi)


x = [x0]
y = [list(C @ x0)[0]]
v = [list(C2 @ x0)[0]]
x_hat = [x0_hat]
y_hat = [list(C @ x0_hat)[0]]
v_hat = [list(C2 @ x0_hat)[0]]

for k in range(len(t)-1):
    x_next = A @ x[k] + B * u[k]
    y_new = C @ x_next
    v_new = C2 @ x_next
    #
    x.append(x_next)
    y.append(list(y_new)[0])
    v.append(list(v_new)[0])
    #
    x_hat_next = (A - L @ C) @ x_hat[k] + B * u[k] + L @ C @ x[k]
    y_hat_new = C @ x_hat_next
    v_hat_new = C2 @ x_hat_next
    #
    x_hat.append(x_hat_next)
    y_hat.append(list(y_hat_new)[0])
    v_hat.append(list(v_hat_new)[0])


fig, axs = plt.subplots(nrows=3, ncols=1, figsize=(10, 6))

axs[0].plot(t, y, color='blue')
axs[0].plot(t, y_hat, color='red')
axs[0].set_title('Position')
axs[0].set_xlabel('time')
axs[0].set_ylabel('position')
axs[0].legend(["p", r'$\hat p$'])

axs[1].plot(t, v, color='blue')
axs[1].plot(t, v_hat, color='red')
axs[1].set_title('velocity')
axs[1].set_xlabel('time')
axs[1].set_ylabel('velocity')
axs[1].legend(["v", r'$\hat v$'])

axs[2].plot(t, u, color='red')
axs[2].set_title('acceleration')
axs[2].set_xlabel('time')
axs[2].set_ylabel('acceleration')
axs[2].legend(['u'])

# fig.suptitle('Kinematic Everything')
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap

# plt.plot(t, u)
#
# # 3. Add labels and a title for clarity
# plt.xlabel("time")
# plt.ylabel("u")
# plt.title("u vs t")

# 4. Display the plot
plt.show()