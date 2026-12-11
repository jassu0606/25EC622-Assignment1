import numpy as np
import matplotlib.pyplot as plt

# Fix random seed for reproducibility
np.random.seed(42)

# Generate sample data
X = np.linspace(-3, 3, 30)
Y = 0.5 * X**3 - 2 * X**2 + X + 3
Y = Y + np.random.normal(0, 3, size=X.shape)

# Generate smooth points for plotting
X_plot = np.linspace(-3, 3, 300)

degrees = [1, 3, 10]

plt.figure(figsize=(10, 6))
plt.scatter(X, Y, color="black", label="Observed data")

for degree in degrees:
    coefficients = np.polyfit(X, Y, degree)
    polynomial = np.poly1d(coefficients)

    Y_pred = polynomial(X_plot)
    Y_train = polynomial(X)

    rmse = np.sqrt(np.mean((Y - Y_train) ** 2))

    plt.plot(
        X_plot,
        Y_pred,
        label=f"Degree {degree}, RMSE={rmse:.2f}"
    )

    print(f"Degree {degree}: Training RMSE = {rmse:.4f}")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Polynomial Curve Fitting")
plt.legend()
plt.grid(True)

plt.savefig("figures/polynomial_fitting.png", dpi=300)
plt.show()
