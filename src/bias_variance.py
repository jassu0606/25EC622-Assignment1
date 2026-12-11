import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(42)

# Experiment parameters
n_samples = 20
n_simulations = 100
noise_std = 0.3
degrees = [1, 3, 9]

# True underlying function
def true_function(x):
    return np.sin(np.pi * x)

# Evaluation points
X_test = np.linspace(-1, 1, 200)
Y_true = true_function(X_test)

# Store predictions for every simulation
all_predictions = {}

for degree in degrees:
    predictions = []

    for simulation in range(n_simulations):

        # Generate a new random training dataset
        X_train = np.random.uniform(-1, 1, n_samples)
        Y_train = true_function(X_train) + np.random.normal(
            0, noise_std, n_samples
        )

        # Fit polynomial model
        coefficients = np.polyfit(X_train, Y_train, degree)
        model = np.poly1d(coefficients)

        # Predict on common evaluation points
        Y_pred = model(X_test)
        predictions.append(Y_pred)

    all_predictions[degree] = np.array(predictions)

# Calculate bias, variance and expected test error
bias_squared = []
variance = []
expected_error = []

for degree in degrees:
    predictions = all_predictions[degree]

    mean_prediction = np.mean(predictions, axis=0)

    bias2 = np.mean((mean_prediction - Y_true) ** 2)
    var = np.mean(np.var(predictions, axis=0))

    total_error = bias2 + var + noise_std ** 2

    bias_squared.append(bias2)
    variance.append(var)
    expected_error.append(total_error)

    print(f"\nPolynomial Degree: {degree}")
    print(f"Bias squared: {bias2:.4f}")
    print(f"Variance: {var:.4f}")
    print(f"Noise variance: {noise_std ** 2:.4f}")
    print(f"Expected test error: {total_error:.4f}")

# Plot bias-variance decomposition
x = np.arange(len(degrees))
width = 0.25

plt.figure(figsize=(9, 6))

plt.bar(x - width, bias_squared, width, label="Bias squared")
plt.bar(x, variance, width, label="Variance")
plt.bar(x + width, expected_error, width, label="Expected test error")

plt.xticks(x, [f"Degree {d}" for d in degrees])
plt.ylabel("Error")
plt.title("Bias-Variance Trade-off")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.savefig("figures/bias_variance.png", dpi=300)
plt.show()

# Plot average model predictions
plt.figure(figsize=(9, 6))
plt.plot(X_test, Y_true, label="True function", linewidth=2)

for degree in degrees:
    mean_prediction = np.mean(all_predictions[degree], axis=0)
    plt.plot(X_test, mean_prediction, label=f"Degree {degree}")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Average Predictions Across Monte Carlo Simulations")
plt.legend()
plt.grid(True)

plt.savefig("figures/monte_carlo_predictions.png", dpi=300)
plt.show()
