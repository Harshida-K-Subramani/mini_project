# Experimental Results Summary: Early Sepsis Prediction (GWO + Random Forest)

## 1. Dataset & Early Prediction Setup
- **Patients Loaded**: 1,999 (150 septic, 1,849 non-septic)
- **Prediction Horizon**: 6 hours prior to clinical sepsis onset
- **Raw Records**: 77,670 | **Duplicates Removed**: 0 | **Post-Onset Records Excluded**: 533
- **Pre-Onset Records Retained**: 77,137 (900 positive / 1.17%)

## 2. Patient-Level Data Split (Zero Leakage)
| split      |   patients |   septic_patients |   non_septic_patients |   records |   positive_records |   negative_records |   positive_rate_pct |
|:-----------|-----------:|------------------:|----------------------:|----------:|-------------------:|-------------------:|--------------------:|
| Train      |       1399 |               105 |                  1294 |     54190 |                630 |              53560 |              1.1626 |
| Validation |        300 |                23 |                   277 |     11194 |                138 |              11056 |              1.2328 |
| Test       |        300 |                22 |                   278 |     11753 |                132 |              11621 |              1.1231 |

## 3. Grey Wolf Optimizer (GWO) Feature Selection
- **Original Features**: 40
- **Selected Features**: 11 (72.50% reduction)
- **GWO Optimization Time**: 255.204 s
- **Selected Feature List**: DBP, Resp, pH, AST, BUN, Chloride, Creatinine, Hct, PTT, WBC, Gender

## 4. Held-Out Test Set Model Comparison
| Model                        |   Selected Features |   Threshold |   Accuracy |   Precision |   Recall (Sensitivity) |   Specificity |   F1-Score |   F2-Score |   ROC-AUC |   Average Precision |   True Negatives |   False Positives |   False Negatives |   True Positives |   Training Time (s) |   GWO Time (s) |   Total Time (s) |
|:-----------------------------|--------------------:|------------:|-----------:|------------:|-----------------------:|--------------:|-----------:|-----------:|----------:|--------------------:|-----------------:|------------------:|------------------:|-----------------:|--------------------:|---------------:|-----------------:|
| Logistic Regression          |                  40 |        0.75 |     0.9429 |      0.0424 |                 0.1894 |        0.9515 |     0.0693 |     0.1119 |    0.6768 |              0.0275 |            11057 |               564 |               107 |               25 |              0.665  |          0     |           0.665  |
| Decision Tree                |                  40 |        0.88 |     0.9261 |      0.075  |                 0.4924 |        0.931  |     0.1301 |     0.233  |    0.7124 |              0.043  |            10819 |               802 |                67 |               65 |              0.6736 |          0     |           0.6736 |
| Random Forest (All Features) |                  40 |        0.12 |     0.8744 |      0.0391 |                 0.4318 |        0.8794 |     0.0717 |     0.1435 |    0.8059 |              0.0411 |            10220 |              1401 |                75 |               57 |              7.5106 |          0     |           7.5106 |
| GWO + Random Forest          |                  11 |        0.51 |     0.8428 |      0.0327 |                 0.4545 |        0.8473 |     0.061  |     0.127  |    0.7198 |              0.0349 |             9846 |              1775 |                72 |               60 |             24.8958 |        255.204 |         280.1    |

## 5. Key Research Observations
- **Highest F2-Score**: `Decision Tree` achieved F2 = 0.2330 (Recall = 0.4924, Precision = 0.0750).
- **Highest ROC-AUC**: `Random Forest (All Features)` achieved ROC-AUC = 0.8059 (AP = 0.0411).
- **GWO + RF vs. Full RF**: GWO + Random Forest reduced features from 40 to 11, with F2 = 0.1270 vs. 0.1435, FP = 1,775, and FN = 72.

## 6. Clinical Trade-Off: False Positives vs. False Negatives
- In early sepsis screening, **False Negatives (missed sepsis)** carry severe clinical risk because delayed antibiotic and fluid resuscitation increases mortality.
- **False Positives (false alarms)** increase clinician alert fatigue and unnecessary diagnostic testing, though they are generally less immediately fatal than missed sepsis.
- Tuning decision thresholds on the validation set to maximize **F2-score** prioritizes sensitivity (recall) over precision, explicitly reflecting this asymmetric clinical cost.
