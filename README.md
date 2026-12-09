# Forest Cover Type Prediction

This repository applies an XGBoost classifier to predict forest cover types from cartographic data for the [Kaggle Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction) competition.

## Overview

The XGBoost classifier in this repository reached 80.49% validation accuracy, 80.72% local test accuracy, and a Kaggle public leaderboard score of 68.00% (0.68002), compared to 71.13% validation accuracy and 69.91% local test accuracy for a Logistic Regression baseline. The competition task is to predict the main tree cover type (7 classes) for 30 by 30 meter plots of land in the Roosevelt National Forest in northern Colorado using map measurements such as elevation, slope, compass aspect, soil type, wilderness area, and distances to water, roads, and fire points. The problem is formulated as a 7-class tabular classification task. Before training, empty soil columns are dropped, horizontal and vertical water distances are combined into a single straight-line distance, and compass aspect angles are converted into sine and cosine components.

## Summary of Work Done

### Data

The dataset comes from the [Kaggle Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction) competition and consists of two CSV files, `train.csv` and `test.csv`. The training file contains 15,120 rows and 56 columns with 0 missing values and 0 duplicate rows. The columns consist of 10 continuous numerical measurements, 4 binary wilderness area indicators, 40 binary soil type indicators, an `Id` column, and the target column `Cover_Type`.

The target variable `Cover_Type` contains integers from 1 to 7. Each class contains exactly 2,160 rows (14.3% per class), so the classes are balanced. The labeled training file is partitioned with stratified sampling into three sets:

- **Training set:** 9,072 rows (60%)
- **Validation set:** 3,024 rows (20%)
- **Local test set:** 3,024 rows (20%)

The unlabeled `test.csv` file is used at the end to generate `submission.csv` for Kaggle.

#### Preprocessing and Clean Up

All cleaning and feature engineering steps are implemented in `clean_and_engineer()` in `utils.py` and executed in `ForestCoverModeling.ipynb`:

- **Dropped columns:** `Id` was removed because it is a row identifier. `Soil_Type7` and `Soil_Type15` were removed because every entry in both columns is 0 in `train.csv`.
- **Hydrology distance:** `Horizontal_Distance_To_Hydrology` and `Vertical_Distance_To_Hydrology` were combined into `Euclidean_Distance_To_Hydrology` using the Pythagorean theorem. For example, a plot with horizontal distance 300 m and vertical distance 40 m receives a Euclidean distance of 302.65 m.
- **Cyclical aspect encoding:** `Aspect` is measured in degrees from 0 to 360. It was converted into `Aspect_sin` and `Aspect_cos` using $\sin(\text{Aspect} \cdot \pi / 180)$ and $\cos(\text{Aspect} \cdot \pi / 180)$ so that 0 degrees and 360 degrees map to the same coordinates (0 and 1). The raw `Aspect` column was dropped after conversion.
- **Target encoding:** `Cover_Type` was shifted from 1–7 to 0–6 because XGBoost requires zero-indexed class labels. Predictions are shifted back by adding 1 before saving `submission.csv`.

#### Data Visualization

Normalized step histograms (`density=True`) with shared bin edges were plotted for all 10 continuous numerical features across all 7 classes.

![Elevation Distribution by Cover Type](images/elevation_distribution.png)

`Elevation` is the strongest single predictor, showing clear peaks for almost every class (Class 7 appears at high elevations and Class 4 appears at low elevations).

![Hillshade 9am Distribution by Cover Type](images/hillshade_9am_distribution.png)

`Hillshade_9am` (along with `Hillshade_Noon` and `Hillshade_3pm`) overlaps heavily across all 7 classes and provides weak standalone separation.

To inspect the binary categorical features, the percentage of rows in each `Cover_Type` belonging to each `Wilderness_Area` is computed in `ForestCoverModeling.ipynb`. `Wilderness_Area4` is concentrated in Classes 3, 4, and 6, while `Wilderness_Area1` and `Wilderness_Area3` appear mainly in Classes 1, 2, 5, and 7.

### Problem Formulation

The input to each model is a matrix of 54 cleaned numerical and binary features. The output is a predicted class label from 0 to 6 (mapped back to 1–7 for Kaggle submission).

Two models were trained:

- **Logistic Regression (Baseline):** A multinomial Logistic Regression model paired with `StandardScaler` provides a simple linear benchmark.
- **XGBoost Classifier (`xgboost.XGBClassifier`):** Gradient boosted decision trees handle medium-sized tabular data with mixed continuous and binary features effectively and require no feature scaling. Key settings: `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `tree_method='hist'`, `random_state=42`, and the default multi-class log-loss objective.

Before generating `submission.csv`, the final XGBoost model is retrained on 100% of `train.csv`.

### Performance

The competition evaluation metric is multi-class classification accuracy, defined as the fraction of rows predicted correctly.

| Model | Features | Validation Accuracy | Local Test Accuracy | Kaggle Public Score |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression (Baseline) | 54 engineered features (scaled) | 71.13% | 69.91% | — |
| XGBoost (`max_depth=6`, `n_estimators=100`) | 54 engineered features | 80.49% | 80.72% | 68.00% (0.68002) |

![Validation Confusion Matrix](images/confusion_matrix.png)

The confusion matrix on the validation set shows strong diagonal accuracy across most classes, with the highest misclassification rates occurring between Classes 1 and 2 and between Classes 3 and 6.

### Conclusions

- XGBoost with default settings achieved 80.49% validation accuracy and 80.72% local test accuracy, outperforming the Logistic Regression baseline (71.13% validation, 69.91% local test).
- The drop from 80.72% local test accuracy to 68.00% on the Kaggle public leaderboard reflects a class distribution shift: `train.csv` has balanced classes, while Kaggle's `test.csv` is heavily weighted toward Classes 1 and 2, which the confusion matrix shows are the two classes the model confuses most often.
- `Elevation` is the most informative single feature for separating forest cover types, while raw hillshade indices provide weak standalone separation.
- Combining horizontal and vertical hydrology distances and converting compass aspect into sine and cosine components prepares geometric variables for tree splits.

### Future Work

- Tune XGBoost hyperparameters (`max_depth`, `learning_rate`, `n_estimators`, `subsample`, and `colsample_bytree`) using cross-validation.
- Engineer hillshade interaction features (such as `Hillshade_9am - Hillshade_3pm` and mean daily hillshade) and combined distance features.
- Benchmark XGBoost against Random Forest, Extra Trees, and LightGBM.

## How to Reproduce Results

### Overview of Files in Repository

- `README.md`: Project documentation, visualizations, and summary of results.
- `utils.py`: Shared functions for data loading, feature summary tables, cleaning/feature engineering, stratified splitting, and plotting.
- `ForestCoverModeling.ipynb`: Main notebook that runs all steps from top to bottom (data loading, feature table, visualizations, cleaning, baseline model, XGBoost evaluation, full-train retraining, and `submission.csv` generation).
- `images/`: Saved PNG plots embedded in `README.md`.
- `requirements.txt`: Required Python packages.
- `.gitignore`: Excludes `data/` and `submission.csv` so raw CSV files are kept out of GitHub.

### Software Setup

Install Python 3.8+ and the required packages (including `xgboost`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib`):

```bash
pip install -r requirements.txt
```

### Data

Raw data files are excluded from this repository. Download them from the [Kaggle competition page](https://www.kaggle.com/competitions/forest-cover-type-prediction) or with the Kaggle CLI:

```bash
kaggle competitions download forest-cover-type-prediction -p data --unzip
```

Place `train.csv` and `test.csv` inside the `data/` directory.

### Running the Code

1. Open `ForestCoverModeling.ipynb` in Jupyter Notebook or VS Code.
2. Run all cells in order from top to bottom.
3. The notebook saves the README figures to `images/`, prints validation and local test accuracy for both models, retrains XGBoost on all of `train.csv`, and writes Kaggle predictions to `submission.csv`.

## Citations

- Kaggle Competition: [Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction).
- Blackard, Jock A., and Denis J. Dean. "Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables." *Computers and Electronics in Agriculture* 24.3 (1999): 131–151.
- Chen, Tianqi, and Carlos Guestrin. "XGBoost: A scalable tree boosting system." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016.
