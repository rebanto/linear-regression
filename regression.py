import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

data = load_diabetes()

X = data.data[:, 2]
y = data.target

m = 0.0
b = 0.0
lr = 0.5
iterations = 1000
n = float(len(X))

error_history = []

for i in range(iterations):
	y_pred = m * X + b # getting predictions

	mse = np.mean((y-y_pred)**2)
	error_history.append(mse)

	# calculating gradients
	dm = (-2/n) * sum(X * (y - y_pred))
	db = (-2/n) * sum(y - y_pred)

  # tweak slope and y-intercept opposite to gradient
	m = m - dm * lr
	b = b - db * lr

	if i % 100 == 0:
		print(f"Iteration {i}: MSE = {mse:.2f}")

print(f"Final m: {m:.4f}")
print(f"Final b: {b:.4f}")
print(f"Final MSE: {error_history[-1]:.2f}")

fig, (ax1, ax2) = plt.subplots(1,2)

ax1.scatter(X, y, label="Data Points")
ax1.plot(X, m*X + b, color='red', label = "Regression Line")
ax1.set_title("BMI vs. Diabetes Progression")
ax1.set_xlabel("BMI (Scaled)")
ax1.set_ylabel("Progression Score")
ax1.legend()

ax2.plot(error_history)
ax2.set_title("Error")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("MSE")

plt.show()
