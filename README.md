# 25EC622 - Machine Learning for Signal Processing

## Assignment 1

Python implementations and experiments for Machine Learning for Signal Processing.

## Objectives

1. Git and Python environment setup.
2. Pairwise Euclidean distance using loops and vectorization.
3. Polynomial curve fitting.
4. Monte Carlo bias-variance analysis.
5. California Housing dataset exploration.

## Project Structure

- src/: Python programs
- figures/: Generated visualizations
- report/: Assignment report
- README.md: Project documentation
- requirements.txt: Dependencies
- .gitignore: Git exclusions

## Installation

Run:

    python -m pip install -r requirements.txt

## Execute Programs

    python src/pairwise_distance.py
    python src/polynomial_fitting.py
    python src/bias_variance.py
    python src/housing_analysis.py

## Experimental Results

### Polynomial Fitting

| Degree | Training RMSE |
|---|---:|
| 1 | 6.0192 |
| 3 | 2.3809 |
| 10 | 2.0918 |

### Bias-Variance Analysis

| Degree | Bias Squared | Variance | Expected Test Error |
|---|---:|---:|---:|
| 1 | 0.2007 | 0.0299 | 0.3206 |
| 3 | 0.0050 | 0.0361 | 0.1311 |
| 9 | 48.5421 | 4416.1792 | 4464.8113 |

### California Housing

- Records: 20,640
- Features: 10
- Missing total_bedrooms values: 207
- Mean house value: 206855.82
- Median income correlation with house value: 0.6881

## Reproducibility

Random seeds are fixed wherever applicable.

## AI Assistance

AI tools were used for learning and debugging. The student is responsible for reviewing and understanding the implementation and results.

## Reproducibility note
Run the commands above from the project root. The generated figures and report are saved in the `figures/` and `report/` folders.
