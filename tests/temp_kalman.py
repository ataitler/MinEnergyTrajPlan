import numpy as np
import matplotlib.pyplot as plt


dt = 0.1
A = 1
B = 0
C = dt*dt/2
R = 0.01
P0 = 10
g0 = 0
end_time = 10000
g = 9.80665
y0 = 100


t = np.linspace(start=0.0, stop=end_time, num=int(end_time/dt))

v = np.random.normal(0, R, len(t))

y = C*g + v

P_k = P0
x_k = g0
P = []
x = []
i = 0
for k in range (len(t)):
    P_next =  P_k - (C*C*P_k*P_k) / (C*C*P_k + R)
    L_k = P_k*C/(C*C*P_k + R)
    x_next = x_k + L_k*(y[i]-C*x_k)
    P.append(P_next)
    x.append(x_next)
    x_k = x_next
    P_k = P_next
    i = i+1

print(x)

fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(10, 6))

axs[0].plot(t, y, color='blue')
axs[0].set_title('Position')
axs[0].set_xlabel('time')
axs[0].set_ylabel('position')
axs[0].legend([r"$P_k$"])

axs[1].plot(t, x, color='blue')
axs[1].set_title('Position')
axs[1].set_xlabel('time')
axs[1].set_ylabel('position')
axs[1].legend([r"$g_k$"])
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
plt.show()