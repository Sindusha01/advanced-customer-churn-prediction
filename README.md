# Advanced Customer Churn Prediction Using Machine Learning and Explainable AI

## Project Overview

This project develops an advanced machine learning system to predict customer churn in the telecommunications industry. It compares traditional machine learning algorithms, advanced gradient boosting models, and a stacking ensemble to identify customers who are likely to discontinue their services.

The project incorporates hyperparameter optimization, class imbalance handling, decision threshold optimization, and Explainable Artificial Intelligence (XAI). An interactive Streamlit application provides customer churn predictions and model performance visualizations.

**Course:** CS 7050 – Data Warehousing and Data Mining

**Project Type:** Individual Academic Project

## Project Objectives

- Predict customer churn using machine learning.
- Compare traditional and advanced classification algorithms.
- Investigate class imbalance handling techniques.
- Optimize model hyperparameters using Optuna.
- Implement a stacking ensemble classifier.
- Optimize the classification decision threshold.
- Interpret model predictions using SHAP.
- Develop an interactive customer churn prediction application.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

| Attribute | Value |
|---|---:|
| Total customer records | 7,043 |
| Original input features | 19 |
| Engineered features | 4 |
| Total input features | 23 |
| Training records | 5,634 |
| Testing records | 1,409 |
| Training/testing split | 80:20 |
| Target variable | Churn |

## Machine Learning Models

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM
6. CatBoost
7. Stacking Ensemble

## Advanced Techniques

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Stratified five-fold cross-validation
- Class weighting
- SMOTENC oversampling
- Optuna hyperparameter optimization
- Stacking ensemble learning
- Decision threshold optimization
- SHAP Explainable AI
- Permutation feature importance

## System Workflow

```text
Customer Churn Dataset
          |
Data Cleaning and Preprocessing
          |
Exploratory Data Analysis
          |
Feature Engineering
          |
Training and Testing Split
          |
Machine Learning Models
          |
Hyperparameter Optimization
          |
Stacking Ensemble
          |
Threshold Optimization
          |
Model Evaluation and Selection
          |
Explainable AI
          |
Streamlit Application
```

## Experimental Results

The following results represent model performance on the held-out test dataset using the default classification threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.34% | 66.11% | 53.21% | 58.96% | 84.17% |
| Decision Tree | 79.56% | 66.54% | 46.26% | 54.57% | 83.52% |
| Random Forest | 79.49% | 64.31% | 51.07% | 56.93% | 84.17% |
| XGBoost | 77.71% | 56.22% | 72.46% | 63.32% | 84.55% |
| LightGBM | 76.79% | 54.65% | 73.80% | 62.80% | 84.46% |
| CatBoost | 78.35% | 57.39% | 71.66% | 63.73% | 84.59% |
| Stacking Ensemble | 80.20% | 64.71% | 55.88% | 59.97% | 84.75% |

## Selected Model

CatBoost was selected through validation-based model selection and threshold optimization.

| Metric | Result |
|---|---:|
| Selected model | CatBoost |
| Optimized threshold | 0.49 |
| Accuracy | 77.93% |
| Balanced accuracy | 76.01% |
| Precision | 56.63% |
| Recall | 71.93% |
| F1-Score | 63.37% |
| ROC-AUC | 84.59% |
| Average precision | 66.28% |

The optimized threshold slightly improved churn detection recall but reduced precision and F1-score on the held-out test dataset.

## Model Performance Visualization

![Model Comparison](results/final_model_comparison.png)

## ROC Curve Comparison

![ROC Curves](results/roc_curve_comparison.png)

## Precision-Recall Curve Comparison

![Precision Recall Curves](results/precision_recall_curves.png)

## Confusion Matrix

![Confusion Matrix](results/best_model_confusion_matrix.png)

## Explainable Artificial Intelligence

SHAP is used to explain the optimized XGBoost model, while permutation importance is used to explain the selected final model.

### SHAP Feature Importance

![SHAP Feature Importance](results/shap_feature_importance.png)

### SHAP Beeswarm Plot

![SHAP Beeswarm](results/shap_beeswarm.png)

### Individual Prediction Explanation

![SHAP Waterfall](results/shap_waterfall.png)

## Streamlit Application

The interactive application contains four pages:

- **Customer Prediction:** Enter customer details and estimate churn risk.
- **Model Performance:** Compare machine learning models and evaluation metrics.
- **Explainable AI:** Explore SHAP and permutation importance visualizations.
- **About Project:** View the project objectives and methodology.

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Imbalanced-learn
- Optuna
- SHAP
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Repository Structure

```text
advanced-customer-churn-prediction/
├── README.md
├── .gitignore
├── Churn_Prediction.ipynb
├── app.py
├── features.py
├── requirements.txt
├── python_version.txt
├── data/
│   └── README.md
├── models/
│   ├── best_churn_model.pkl
│   └── model_metadata.json
└── results/
    └── Experimental results and visualizations
```

## Installation and Execution

Download or clone this repository and open the project folder in a terminal.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

Use the Python version documented in `python_version.txt` for better compatibility with the serialized model.

## Reproducing the Experiments

1. Open `Churn_Prediction.ipynb` in Google Colab.
2. Obtain the dataset using the instructions in the `data` directory.
3. Upload the dataset archive when prompted.
4. Execute the notebook cells sequentially.
5. Review the generated experimental results and visualizations.
6. Export the trained model and application files.

## Limitations

- The dataset represents a specific telecommunications customer population.
- Model predictions may not generalize to other industries.
- Predicted churn probabilities are not independently calibrated.
- SHAP explanations represent predictive associations rather than causal relationships.
- Threshold optimization does not guarantee improved performance on unseen data.
- The application is an academic prototype rather than a production deployment.

## Future Work

- Deep learning models for customer churn prediction.
- Real-time customer data integration.
- Probability calibration.
- Cost-sensitive learning.
- Automated model retraining.
- Cloud deployment.
- Personalized customer retention strategies.

## Conclusion

This project demonstrates the application of advanced machine learning and Explainable AI to telecommunications customer churn prediction. The experimental results highlight the importance of evaluating precision, recall, F1-score, and ROC-AUC rather than relying exclusively on accuracy.

The Streamlit application integrates the selected machine learning model with an interactive interface for customer churn prediction and model interpretation.

## Author

Individual Academic Project

CS 7050 – Data Warehousing and Data Mining