import numpy as np
import matplotlib.pyplot as plt

r = np.linspace(0, 1, 1000)
eps = 1e-5
reward = -1 - (np.log(eps + r) / np.log(1 + eps)) / (1.2 * 1e6)
# (np.log(eps + tardiness_increasement) / np.log(eps + 1)) / (1.2 * 1e6)
plt.plot(r, reward)
plt.xlabel("Raw Metric r")
plt.ylabel("Reward / Penalty")
plt.title("Log-type Reward: Sharp penalty near zero")
plt.grid(True)
plt.show()
