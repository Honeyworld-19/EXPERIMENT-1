import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

days = np.array([1, 2, 3, 4, 5, 6, 7]).reshape(-1, 1)
temps = np.array([22, 21, 23, 24, 22, 25, 26])

model = LinearRegression()
model.fit(days, temps)

f_days = np.array([8, 9, 10]).reshape(-1, 1)
f_temps = model.predict(f_days)

plt.scatter(days, temps, color='blue', label='Past Temps')
plt.plot(f_days, f_temps, color='red', label='Predicted Temps')
plt.xlabel('Day')
plt.ylabel('Temperature (°C)')
plt.title('Simple Weather Prediction')
plt.legend()
plt.grid(True)
plt.show()