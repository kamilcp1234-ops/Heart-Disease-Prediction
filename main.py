import pandas as pd

# Load dataset
df = pd.read_csv("heart.csv")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)

# Check remaining duplicates
print("\nRemaining Duplicates:")
print(df.duplicated().sum())

# Check target distribution
print("\nTarget Distribution:")
print(df["target"].value_counts())

# Save cleaned dataset
df.to_csv("cleaned_heart.csv", index=False)

from sklearn.model_selection import train_test_split

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)

# Train the model
dt_model.fit(X_train, y_train)

# Make predictions
y_train_pred = dt_model.predict(X_train)
y_test_pred = dt_model.predict(X_test)

# Evaluate the model
print("\nDecision Tree Results:")
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Testing Accuracy:", accuracy_score(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

print("\nTree Depth:", dt_model.get_depth())

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(30, 15))

plot_tree(
    dt_model,
    feature_names=X.columns.tolist(),
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree - Without Depth Restriction")
plt.savefig("decision_tree.png", dpi=300, bbox_inches="tight")
plt.show()

# Decision Tree with restricted depth
dt_limited = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Train the model
dt_limited.fit(X_train, y_train)

# Make predictions
limited_train_pred = dt_limited.predict(X_train)
limited_test_pred = dt_limited.predict(X_test)

# Evaluate the model
print("\nDecision Tree With Restricted Depth:")
print("Training Accuracy:", accuracy_score(y_train, limited_train_pred))
print("Testing Accuracy:", accuracy_score(y_test, limited_test_pred))
print("Tree Depth:", dt_limited.get_depth())

# Visualize the restricted tree
plt.figure(figsize=(18, 8))

plot_tree(
    dt_limited,
    feature_names=X.columns.tolist(),
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title("Decision Tree - Maximum Depth 3")
plt.savefig("decision_tree_limited.png", dpi=300, bbox_inches="tight")
plt.show()

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)

# Evaluate the model
print("\nRandom Forest Results:")
print("Training Accuracy:", accuracy_score(y_train, rf_train_pred))
print("Testing Accuracy:", accuracy_score(y_test, rf_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_test_pred))

# Random Forest with restricted tree depth
rf_limited = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

# Train the model
rf_limited.fit(X_train, y_train)

# Make predictions
rf_limited_train_pred = rf_limited.predict(X_train)
rf_limited_test_pred = rf_limited.predict(X_test)

# Evaluate the model
print("\nRandom Forest With Restricted Depth:")
print("Training Accuracy:", accuracy_score(y_train, rf_limited_train_pred))
print("Testing Accuracy:", accuracy_score(y_test, rf_limited_test_pred))

# Random Forest feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_limited.feature_importances_
})

# Sort by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Visualize feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.gca().invert_yaxis()
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig("feature_importance.png", dpi=300)
plt.show()

from sklearn.model_selection import cross_val_score, StratifiedKFold

# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# All four models
models = {
    "Decision Tree": dt_model,
    "Decision Tree (Depth 3)": dt_limited,
    "Random Forest": rf_model,
    "Random Forest (Depth 3)": rf_limited
}

print("\nCross-Validation Results:")

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print(f"\n{name}")
    print("Fold Accuracies:", scores)
    print("Mean Accuracy:", scores.mean())
    print("Standard Deviation:", scores.std())