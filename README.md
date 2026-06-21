# 🏀 NBA Player Longevity Prediction: Feature Engineering Evaluation

## 📌 Project Overview
This project constructs a production-ready feature engineering pipeline using a historical dataset of NBA rookie performance statistics. The goal is to process raw categorical and continuous parameters, eliminate data noise, neutralize severe multicollinearity, and engineer advanced composite performance metrics to prepare a highly predictive dataset for predicting whether a rookie's career length will meet or exceed 5 years (`target_5yrs`).

---

## 🛠️ Feature Engineering Workflow Architecture

### 1. Data Isolation & Leakage Prevention
* **Target Feature Extraction:** Isolated `target_5yrs` as our primary binary classification target metric.
* **Noise Filtering:** Dropped structural indexing columns and text arrays like `name` and `Unnamed: 0`. These elements have high cardinality and contain zero predictive performance signals, meaning they act as noise or cause data leakage if left in an ML model.

### 2. Multi-Collinearity Remediation
A correlation matrix analysis revealed major feature clusters operating with extreme, overlapping correlation coefficients ($r > 0.90$):
* **Field Goal Metrics:** `pts`, `fgm`, and `fga` were nearly perfectly correlated.
* **Rebounding Vectors:** `reb` exhibited an exact linear dependency with its subcomponents `oreb` and `dreb`.

**Action Taken:** To establish statistical independence among features, redundant continuous inputs (`fgm`, `fga`, and `dreb`) were dropped from the operational data matrix.

### 3. Engineering of Composite Metrics
To boost the model's pattern recognition accuracy, two advanced composite domain metrics were constructed:
* **Points Per Minute (PPM):** Calculated as `pts / min`. This metric decouples scoring volume from total court time, isolating a player's raw offensive density.
* **Player Efficiency Score (PES):** A comprehensive proxy formula: `(pts + reb + ast + stl + blk) - tov`. This consolidates full-court performance signals into a single, comprehensive value tracking positive metrics against possession turnovers.

---

## 📈 Engineering Pipeline Discoveries & Takeaways
* **Data Integrity Verification:** Confirmed stable data dimensions across all 1,340 player profiles, applying median imputation across any emerging null spaces.
* **Engineered Feature Verification:** Exploratory visualization confirms that both **Points Per Minute** and the **Player Efficiency Score** exhibit clear statistical separation between players who last less than 5 years and those who hit the 5+ year benchmark. This confirms our engineered inputs provide clean, predictive signals for downstream classification models.
### 🔄 Update Note: Class Balance & Feature Scaling Implementation
* **Class Balance Verification:** Analyzed the `target_5yrs` distribution, showing a split of roughly 62% positive classes (players lasting 5+ years) to 38% negative classes. This baseline confirms a stable target profile that does not require synthetic oversampling (SMOTE).
* **Feature Standardization:** Implemented `StandardScaler` to translate all numerical features onto a uniform scale (Mean = 0, Standard Deviation = 1). This critical step prevents features with naturally large scales (like total minutes) from disproportionately dominating distance-based metrics or regression weights during model training.
