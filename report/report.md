# 25EC622 – Machine Learning for Signal Processing

## Assignment 1: Implementation and Analysis



### 1. Introduction



This assignment explores fundamental machine learning concepts through Python programming and numerical experiments. The work covers pairwise Euclidean distance computation, polynomial curve fitting, the bias-variance trade-off, and exploratory analysis of the California Housing dataset.



### 2. Objectives



- Implement pairwise Euclidean distance using loops and vectorization.

- Study polynomial curve fitting with different polynomial degrees.

- Understand the bias-variance trade-off using Monte Carlo simulations.

- Explore the California Housing dataset using statistical analysis and visualization.

- Practice Python programming, Git version control, and reproducible experiments.



### 3. Pairwise Euclidean Distance



The Euclidean distance between two feature vectors is:



\[

d(x_i,x_j)=\sqrt{\sum_{k=1}^{n}(x_{ik}-x_{jk})^2}

\]



Two approaches were implemented:



1. **Loop-based approach:** Calculates the distance between every pair of observations using nested loops.

2. **Vectorized approach:** Uses NumPy array operations to calculate distances efficiently.



The resulting distance matrices were compared to verify that both implementations produce equivalent results.



**Observation:** Both methods produced matching distance matrices. Vectorization reduces the need for explicit Python loops and can improve computational efficiency.



### 4. Polynomial Curve Fitting



Polynomial regression was implemented to study the effect of model complexity on fitting performance.



The polynomial model is:



\[

y = w_0+w_1x+w_2x^2+\cdots+w_dx^d

\]



Three polynomial degrees were evaluated.



| Polynomial Degree | Training RMSE |

|---|---:|

| 1 | 6.0192 |

| 3 | 2.3809 |

| 10 | 2.0918 |



**Observation:** The degree-1 model underfits the data. Higher-degree models provide more flexibility. Although degree 10 has the lowest training RMSE, training error alone does not establish better generalization.



**Figure:** `figures/polynomial_fitting.png`



### 5. Bias-Variance Trade-off



The bias-variance trade-off was investigated using Monte Carlo simulations. Multiple datasets were generated with noise, and polynomial models of different degrees were evaluated.



The expected prediction error can be expressed as:



\[

E\[(y-\hat f(x))^2]

=

Bias(\hat f(x))^2+Variance(\hat f(x))+\sigma^2

\]



where \(\sigma^2\) represents the noise variance.



Experimental results:



| Degree | Bias Squared | Variance | Expected Test Error |

|---|---:|---:|---:|

| 1 | 0.2007 | 0.0299 | 0.3206 |

| 3 | 0.0050 | 0.0361 | 0.1311 |

| 9 | 48.5421 | 4416.1792 | 4464.8113 |



**Observation:** The degree-3 model achieved the lowest expected test error among the evaluated models. The degree-9 model exhibited very high variance and numerical instability, illustrating the danger of excessive model complexity.



**Figures:**

- `figures/bias_variance.png`

- `figures/monte_carlo_predictions.png`



### 6. California Housing Dataset Analysis



The California Housing dataset was explored using Pandas and Matplotlib.



Dataset summary:



| Property | Value |

|---|---:|

| Number of records | 20,640 |

| Number of columns | 10 |

| Missing `total_bedrooms` values | 207 |

| Mean median house value | 206,855.82 |



The correlation between median income and median house value was approximately 0.6881.



**Observation:** Median income showed a positive relationship with median house value. The dataset also contained missing values in the `total_bedrooms` column, which should be handled before model training.



**Figures:**

- `figures/housing_distribution.png`

- `figures/income_vs_house_value.png`

- `figures/housing_correlation.png`



### 7. Tools and Technologies



- Python 3.14.11

- NumPy

- Pandas

- Matplotlib

- SciPy

- Git and Git Bash



### 8. Conclusion



This assignment provided practical experience with numerical computation, regression, model complexity, statistical analysis, and data visualization.



The experiments demonstrated that vectorized operations can simplify numerical computations, polynomial degree affects model fitting, and excessive model complexity can lead to high variance. The California Housing analysis also demonstrated the importance of exploratory data analysis, missing-value identification, and understanding feature relationships.



Overall, the assignment strengthened practical Python programming and machine learning fundamentals.

