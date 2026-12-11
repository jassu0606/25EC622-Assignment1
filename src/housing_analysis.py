import pandas as pd
import matplotlib.pyplot as plt

# Load California Housing dataset
url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

df = pd.read_csv(url)

# Basic dataset information
print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN INFORMATION ---")
print(df.info())

print("\n--- DESCRIPTIVE STATISTICS ---")
print(df.describe())

# Missing value analysis
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Correlation between numerical features
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

print("\n--- CORRELATION WITH HOUSE VALUE ---")
print(correlation["median_house_value"].sort_values(ascending=False))

# Histogram of house values
plt.figure(figsize=(9, 6))
plt.hist(df["median_house_value"], bins=50, edgecolor="black")
plt.xlabel("Median House Value")
plt.ylabel("Frequency")
plt.title("Distribution of California House Values")
plt.grid(alpha=0.3)
plt.savefig("figures/housing_distribution.png", dpi=300)
plt.show()

# Median income versus house value
plt.figure(figsize=(9, 6))
plt.scatter(
    df["median_income"],
    df["median_house_value"],
    alpha=0.2
)
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Median Income vs House Value")
plt.grid(alpha=0.3)
plt.savefig("figures/income_vs_house_value.png", dpi=300)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")
plt.xticks(range(len(correlation.columns)), correlation.columns,
           rotation=90)
plt.yticks(range(len(correlation.columns)), correlation.columns)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("figures/housing_correlation.png", dpi=300)
plt.show()

print("\nHousing analysis completed.")
