# Titanic Survival Prediction

A beginner machine learning project that predicts whether a Titanic passenger survived, using Logistic Regression and K-Nearest Neighbours.

## Dataset
Titanic dataset from seaborn (`sns.load_dataset('titanic')`): 891 passengers, 15 columns.
Features used: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`. Target: `survived`.

## Workflow
1. **Cleaning:** dropped `deck` (about 77% missing), filled `age` with the median and `embarked` with the mode.
2. **EDA:** survival by gender, survival by class, box plot of fares.
3. **Preprocessing:** one-hot encoding, 80/20 train-test split, standardisation.
4. **Models:** Logistic Regression and K-NN (k = 5).

## Results
| Model | Test accuracy |
|---|---|
| Logistic Regression | 0.810 |
| K-NN (k=5) | 0.804 |

Logistic Regression precision/recall: class 0 = 0.83 / 0.86, class 1 = 0.79 / 0.74.

## Tech stack
Python, pandas, seaborn, matplotlib, scikit-learn, Google Colab.

## Run it
Open `titanic-survival-prediction.ipynb` in Google Colab and choose Runtime, then Run all.

## Next steps
Cross-validation, hyperparameter tuning, feature engineering (title, family size), and trying Random Forest.

## Author
Saheli Sarkar
