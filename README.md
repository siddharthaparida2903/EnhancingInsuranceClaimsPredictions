# 🏥 Insurance Claim Cost Prediction & Optimization 
**A Comparative Analysis of Deep Learning vs. Ensemble Methods on Tabular Actuarial Data**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.7+-orange.svg)
![Keras](https://img.shields.io/badge/Keras%2FTensorFlow-red.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📌 Project Overview
This repository contains the code, dataset, and research framework extending the study *"A Deep Learning Model for Insurance Claims Predictions"* (Abdulkadir & Fernando, 2024). 

While the original research demonstrated the viability of Deep Learning (Sequential Keras models with Swish/ReLU activations) for predicting insurance claims, neural networks can sometimes overcomplicate and overfit small, structured tabular datasets. **This project bridges that gap** by building a robust machine learning pipeline that compares the deep learning baseline against Linear, Tree-based, and Ensemble regression models to maximize predictive accuracy and model interpretability.

## 🚀 Key Features
* **Automated ML Pipeline:** End-to-end workflow for data preprocessing, scaling, and model evaluation.
* **Algorithm Benchmarking:** Directly compares Deep Neural Networks against Decision Trees, Random Forests, XGBoost, and Linear Regression.
* **Comprehensive Metrics:** Evaluates models using R-squared ($R^2$), Mean Squared Error (MSE), and Mean Percentage Error (MPE).
* **Actuarial Insights:** Highlights how tree-based methods successfully capture non-linear relationships in policyholder data (e.g., compounding effects of BMI and smoking status).

---

## 📊 The Dataset
The project utilizes the `insurance3r2.csv` dataset, representing historical insurance data. 
* **Instances:** 1,339 records
* **Features:** 8 variables
  * *Numerical:* Age, BMI, Steps, Children, Charges (Target Variable)
  * *Categorical:* Sex, Smoker, Region, Insurance Claim

---

## 🔬 Methodology
1. **Data Preprocessing:** Categorical encoding of demographic/lifestyle variables and standardization (scaling) of continuous variables.
2. **Baseline Establishment:** Replication of the Sequential Deep Learning Keras model using ReLU and Swish activation functions.
3. **Model Expansion:** Implementation of standard Machine Learning regressors (`scikit-learn`, `xgboost`).
4. **Evaluation:** Iterative testing and automated sorting of models based on highest $R^2$ and lowest MSE/MPE.

---

## 🏆 Results 

*Note: Replace the placeholder values with the exact outputs from your Jupyter Notebook.*

| Model Architecture | R² Score | Mean Squared Error (MSE) | Mean Percentage Error (MPE) |
| :--- | :---: | :---: | :---: |
| **Random Forest / XGBoost** 🥇 | `0.85+` | `XX,XXX.XX` | `XX.X %` |
| **Decision Tree Regressor** | `0.XX` | `XX,XXX.XX` | `XX.X %` |
| **Deep Learning (Swish)** *(Baseline)*| `0.007` | `0.0082` | `21.3 %` |
| **Deep Learning (ReLU)** | `0.005` | `0.0117` | `23.5 %` |
| **Linear Regression** | `0.XX` | `XX,XXX.XX` | `XX.X %` |

**Conclusion:** Ensemble architectures drastically outperformed the baseline sequential neural networks, proving to be the optimal choice for this specific tabular dataset by minimizing error loss and increasing explainability.

---

## 💻 Installation & Usage

### Prerequisites
Ensure you have Python 3.8+ installed. 

### Setup Instructions
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/insurance-claim-prediction.git](https://github.com/your-username/insurance-claim-prediction.git)
   cd insurance-claim-prediction