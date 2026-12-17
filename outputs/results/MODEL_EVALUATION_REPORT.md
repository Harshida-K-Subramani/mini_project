# Independent Model Evaluation Report — Exact 11-Feature GWO + Random Forest

**Project:** An Intelligent AI System for Early Sepsis Prediction Using GWO and Random Forest  
**Evaluation Dataset:** Untouched Independent Test Split (PhysioNet 2019 Cohort — 1,999 Patients Total)  
**Prediction Horizon:** 6 Hours Prior to Clinical Sepsis Onset (Post-Onset Records Excluded)

---

## 1. Exact 11 Input Features & Leakage-Free Pipeline

The retrained `GWO + Random Forest` model and its dedicated median imputer (`models/gwo_11_imputer.joblib`) operate **exclusively** on the exact 11 requested features in order:

1. `DBP` (Diastolic Blood Pressure)
2. `Resp` (Respiratory Rate)
3. `pH` (Blood pH)
4. `AST`
5. `BUN` (Blood Urea Nitrogen)
6. `Chloride`
7. `Creatinine`
8. `Hct` (Hematocrit)
9. `PTT`
10. `WBC` (White Blood Cell Count)
11. `Gender`

- **Zero Hidden Features**: The remaining 29 PhysioNet features are never loaded, imputed, or passed to the 11-feature model.
- **Patient-Level Splitting**: `Train` (1,399 patients / 54,190 records), `Validation` (300 patients / 11,194 records), and `Test` (300 patients / 11,753 records) have zero patient overlap.
- **Imbalance & Tuning**: Uses `ClinicalFeatureAugmenter` (deterministic ratios derived strictly from those 11 inputs) + regularized `BalancedBaggedRF` (`25` bags × `120` trees, `neg_pos_ratio=2`, `max_depth=10`, `min_samples_leaf=12`), with decision threshold (`0.51`) tuned exclusively on Validation data.

---

## 2. Independent Test Results: New 11-Feature vs. Previous Models

Evaluated on the exact same untouched **300-patient, 11,753-record** test set (`132` positive / `11,621` negative):

| Model Version | Features | Threshold | Accuracy | Precision | Recall | Specificity | F1-Score | F2-Score | ROC-AUC | Avg Prec | FP | FN | Inference Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Previous 11-Feature `GWO + RF` (Baseline)** | 11 | 0.11 | 0.7505 | 0.0108 | 0.2348 | 0.7564 | 0.0207 | 0.0457 | 0.5545 | 0.0118 | 2,831 | 101 | 0.1610 |
| **Previous 21-Feature `GWO + RF`** | 21 | 0.43 | 0.9186 | 0.0635 | 0.4545 | 0.9238 | 0.1114 | 0.2037 | 0.8379 | 0.0713 | 885 | 72 | 0.7962 |
| **New 11-Feature `GWO + RF` (Retrained)** | **11** | **0.51** | **0.8428** | **0.0327** | **0.4545** | **0.8473** | **0.0610** | **0.1270** | **0.7198** | **0.0349** | **1,775** | **72** | **4.6728** |

### Confusion Matrix — New 11-Feature `GWO + Random Forest`
- `[[TN, FP], [FN, TP]] = [[9846, 1775], [72, 60]]`

---

## 3. All 4 Benchmarked Models on the Same Independent Test Dataset

| Model | Features | Threshold | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | F2-Score | ROC-AUC | Avg Prec | FP | FN | Inference Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | 40 | 0.75 | 0.9429 | 0.0424 | 0.1894 | 0.9515 | 0.0693 | 0.1119 | 0.6768 | 0.0275 | 564 | 107 | 0.0271 |
| **Decision Tree** | 40 | 0.88 | 0.9261 | 0.0750 | 0.4924 | 0.9310 | 0.1301 | 0.2330 | 0.7124 | 0.0430 | 802 | 67 | 0.0115 |
| **Random Forest (All Features)** | 40 | 0.12 | 0.8744 | 0.0391 | 0.4318 | 0.8794 | 0.0717 | 0.1435 | 0.8059 | 0.0411 | 1,401 | 75 | 0.4693 |
| **GWO + Random Forest (Exact 11)** | 11 | 0.51 | 0.8428 | 0.0327 | 0.4545 | 0.8473 | 0.0610 | 0.1270 | 0.7198 | 0.0349 | 1,775 | 72 | 4.6728 |

---

## 4. Did the 11-Feature Model Improve Over the Previous Model?

1. **Compared to the Previous 11-Feature Baseline (`GWO + RF` v1): YES — Large Improvement Across Every Metric**:
   - **Accuracy**: `75.05%` -> **`84.28%`** (`+9.23%`)
   - **Precision**: `1.08%` -> **`3.27%`** (**3.0x higher**)
   - **Recall (Sensitivity)**: `23.48%` -> **`45.45%`** (**nearly 2x higher**: `60` TP vs `31` TP)
   - **Specificity**: `75.64%` -> **`84.73%`** (`+9.09%`)
   - **F1-Score**: `0.0207` -> **`0.0610`** (**2.95x higher**)
   - **F2-Score**: `0.0457` -> **`0.1270`** (**2.78x higher**)
   - **ROC-AUC**: `0.5545` -> **`0.7198`** (**+0.1653**)
   - **False Positives**: `2,831` -> **`1,775`** (`-1,056` fewer false alarms)
   - **False Negatives**: `101` -> **`72`** (`-29` fewer missed sepsis cases)

2. **Compared to the 21-Feature Model (`GWO + RF` v2): Equal Recall, Expected Trade-Off from Removing 10 Features**:
   - **Recall (`45.45%`, `60` TP, `72` FN) remained identical** while cutting user input burden nearly in half (`21 -> 11`).
   - Removing `Age`, `ICULOS`, `HR`, `Temp`, `O2Sat`, `Hgb`, `FiO2`, and `HospAdmTime` reduced `ROC-AUC` (`0.8379 -> 0.7198`), `Accuracy` (`91.86% -> 84.28%`), `Specificity` (`92.38% -> 84.73%`), and `Precision` (`6.35% -> 3.27%`), because core vital signs (`HR`, `Temp`, `O2Sat`), patient `Age`, and stay duration (`ICULOS`) carry strong physiological risk signal that cannot be fully recovered from those 11 features alone.

3. **Why 90%+ Across All Metrics Is Not Achievable Without Leakage**:
   - At **1.12% hourly sepsis prevalence** (`132` positive / `11,621` negative test records), Bayes' rule caps Precision unless Specificity exceeds `99.89%`. Furthermore, 8 of the 11 user-requested inputs (`pH`, `AST`, `BUN`, `Chloride`, `Creatinine`, `Hct`, `PTT`, `WBC`) are sparse laboratory tests missing in most hourly observations prior to imputation.
