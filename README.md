# Machine Learning-Based Fraudulent Financial Transaction Detection Using PaySim

**Module:** UFCED1-12-M — Machine Learning and Predictive Analytics (TSI / UWE)  
**Problem Type:** Supervised Binary Classification (`isFraud`: 0 = Legitimate, 1 = Fraudulent)  
**Environment:** Google Colab (Python 3)

## 1. Project Overview
This project develops, evaluates, and compares supervised machine learning models to detect fraudulent mobile money transactions on the synthetic **PaySim** dataset (`6,362,620` rows, `11` columns, `773.7:1` class imbalance). All preprocessing, encoding, and scaling are executed inside leakage-free `scikit-learn` pipelines on a stratified 80/20 train/test split.

## 2. Dataset Access
The raw CSV (`PS_20174392719_1491204439457_log.csv`, ~470.67 MB) exceeds GitHub's file size limit and is hosted on Kaggle:
- **Download Link:** [PaySim Synthetic Financial Datasets for Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/ealaxi/paysim1)

## 3. Instructions to Run the Code (Google Colab)
1. Download `PS_20174392719_1491204439457_log.csv` from the Kaggle link above.
2. Upload the CSV to your Google Drive at:  
   `My Drive/Machine Learning Project/Dataset/PS_20174392719_1491204439457_log.csv`  
   *(Or update the `file_path` variable in Cell 3 to match your Drive folder.)*
3. Open `PaySim_Fraud_Detection_Jaswanth.ipynb` in [Google Colab](https://colab.research.google.com/).
4. Click **Runtime → Run all** (standard CPU runtime is sufficient; total execution time is ~5–6 minutes).
5. Grant Google Drive access when prompted in Cell 3.

### Core Dependencies (Pre-installed in Google Colab)
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`

## 4. Summary of Verified Test-Set Results (`1,272,524` Isolated Rows)
| Model | Train Time (s) | Precision | Recall | F1-Score | PR-AUC | FP | FN | Est. Business Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Classifier (Baseline) | 0.25 | 0.0000 | 0.0000 | 0.0000 | 0.0013 | 0 | 1,643 | 2,382,675,000.00 |
| Logistic Regression (Balanced) | 54.46 | 0.0335 | 0.9805 | 0.0647 | 0.6699 | 46,512 | 32 | 2,171,454.00 |
| Random Forest (Balanced, depth=12) | 148.81 | 1.0000 | 0.9976 | 0.9988 | 0.9978 | 0 | 4 | 606,186.20 |
| **XGBoost (Balanced, hist)** | **67.26** | **0.9420** | **0.9982** | **0.9693** | **0.9982** | **101** | **3** | **329,225.40** |

**Recommended Model:** **XGBoost (Balanced, hist)** — achieves the highest PR-AUC (`0.9982`), highest Recall (`0.9982`), lowest total business cost (`329,225.40`), and trains 2.2× faster than Random Forest.
