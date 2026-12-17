
# Heart Disease Prediction Using Decision Tree and Random Forest

## Project Overview

This project implements Decision Tree and Random Forest classifiers to predict heart disease using patient data. The project focuses on tree-based classification, overfitting analysis, depth control, feature importance, and cross-validation.

## Dataset

- Dataset: Heart Disease Dataset
- Source: Kaggle
- Original records: 1025
- Duplicate records removed: 723
- Cleaned records: 302
- Input features: 13
- Target column: target

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- VS Code

## Project Workflow

### 1. Data Preprocessing

- Loaded and inspected the dataset.
- Checked for missing values.
- Removed duplicate records.
- Analyzed target distribution.
- Split the dataset into 80% training and 20% testing data.

### 2. Decision Tree Classification

- Trained a Decision Tree classifier.
- Evaluated training and testing accuracy.
- Visualized the trained Decision Tree.
- Identified signs of overfitting.
- Restricted the maximum tree depth to 3.

### 3. Random Forest Classification

- Trained a Random Forest classifier with 100 trees.
- Evaluated model performance.
- Restricted the maximum tree depth to 3.
- Compared results with Decision Tree models.

### 4. Feature Importance

Analyzed feature importance using Random Forest.

The five most important features were:

- Chest pain type (cp): 23.57%
- Number of major vessels (ca): 14.66%
- Maximum heart rate (thalach): 13.49%
- Exercise-induced angina (exang): 12.32%
- Thallium stress test category (thal): 12.28%

### 5. Cross-Validation

Performed 5-fold stratified cross-validation on the training dataset to evaluate model performance and consistency.

## Model Performance

| Model | Training Accuracy | Testing Accuracy | CV Accuracy |
|---|---|---|---|
| Decision Tree | 100% | 80.33% | 78.01% |
| Decision Tree (Depth 3) | 85.89% | 80.33% | 75.92% |
| Random Forest | 100% | 75.41% | 85.04% |
| Random Forest (Depth 3) | 88.38% | 77.05% | 84.63% |

## Visualizations

### Decision Tree Without Depth Restriction

![Decision Tree](decision_tree.png)

### Decision Tree With Restricted Depth

![Restricted Decision Tree](decision_tree_limited.png)

### Random Forest Feature Importance

![Feature Importance](feature_importance.png)

## Key Findings

- Restricting tree depth reduced the training-testing accuracy gap.
- Decision Tree achieved the highest testing accuracy of 80.33%.
- Random Forest achieved the highest cross-validation accuracy of 85.04%.
- Chest pain type was the most important feature in the restricted Random Forest.
- Cross-validation provided a more comprehensive comparison of model performance.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Conclusion

This project demonstrates the implementation and evaluation of Decision Tree and Random Forest classifiers. It highlights the importance of controlling model complexity, analyzing feature importance, and using cross-validation to assess model performance.

The project is intended for educational purposes and not for clinical diagnosis.

## Author

Kamil CP

AI & ML Internship - Elevate Labs

Task 5: Decision Trees and Random Forests
