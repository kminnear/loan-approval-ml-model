# Loan Approval Prediction – Machine Learning Model

## Overview

This project implements a **machine learning pipeline to predict loan approval outcomes** based on applicant financial and demographic information.
The goal is to assist financial institutions in **automating loan risk evaluation** and improving decision-making through data-driven predictions.

This project was developed as part of coursework in **Advanced AI and Machine Learning** and demonstrates practical implementation of an end-to-end ML workflow including preprocessing, training, optimization, and evaluation.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

Development Environment:

* Python 3.x
* Visual Studio Code

---

## Machine Learning Pipeline

The project follows a standard ML workflow:

1. Data ingestion
2. Data preprocessing and feature preparation
3. Baseline model training
4. Model optimization
5. Performance evaluation

---

## Model Performance

Example evaluation metrics from the trained model:

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 0.8700 |
| Precision | 0.9348 |
| Recall    | 0.8836 |
| F1 Score  | 0.9085 |

These metrics indicate strong predictive performance and balanced classification capability.

---

## Project Structure

loan-approval-ml-model/

```
data/
   raw/
      loanapproval.csv
   processed/
      loan_processed.csv

models/
   baseline_logreg.joblib
   tuned_logreg.joblib

preprocess.py
train.py
tune.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/kminnear/loan-approval-ml-model.git
cd loan-approval-ml-model
```

Install dependencies:

```bash
pip install pandas scikit-learn numpy joblib
```

---

## Running the Project

### 1. Add Dataset

Place the dataset in:

```
data/raw/loanapproval.csv
```

### 2. Preprocess Data

```
python preprocess.py
```

Output:

```
data/processed/loan_processed.csv
```

---

### 3. Train Baseline Model

```
python train.py
```

Output model:

```
models/baseline_logreg.joblib
```

---

### 4. Run Model Optimization

```
python tune.py
```

Output optimized model:

```
models/tuned_logreg.joblib
```

---

## Key Learning Outcomes

This project demonstrates:

* Machine learning pipeline development
* Data preprocessing and feature preparation
* Model training and evaluation
* Hyperparameter optimization
* Model performance analysis

---

## Future Improvements

Potential enhancements include:

* Testing additional algorithms such as Random Forest or Gradient Boosting
* Feature engineering improvements
* Model explainability using SHAP or feature importance
* Deployment as an API for real-time predictions

---

## Author

Kyle Minnear
Computer Science – Machine Learning Focus


