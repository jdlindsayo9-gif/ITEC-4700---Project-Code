
# ITEC 4700 - Artificial Intelligence
# Semester Project
# 6 Nov 2025
# Data Model Take 2 (Supervised Learning with Decision Tree)
# Dataset: Customer Review Patterns & Buying Decisions


# 1. Upload and Import Libraries

from google.colab import files
uploaded = files.upload()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from textblob import TextBlob


# 2. Load and Inspect Data

filename = list(uploaded.keys())[0]
print(f"Loaded file: {filename}")
df = pd.read_csv(filename)

print("\nBasic Info:")
print(df.info())
print("\nFirst 5 rows:")
display(df.head())

# Drop missing values
df = df.dropna()
print(f"\nData cleaned: {df.shape[0]} rows remaining after removing missing values.")


# 3. Quick Data Overview

# Plot distribution of numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols].hist(figsize=(12,8), bins=20)
plt.suptitle("Distribution of Numeric Features")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# 4. Feature Engineering

# Convert review text to sentiment score if available
if 'Review' in df.columns:
    df['Sentiment'] = df['Review'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

# Select features (adjust based on dataset)
features = [col for col in ['Age', 'Rating', 'Likes', 'Sentiment', 'Sales', 'Engagement'] if col in df.columns]
X = df[features]

# Define target variable
if 'Purchased' in df.columns:
    df['WillBuy'] = df['Purchased'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)
elif 'Sales' in df.columns:
    df['WillBuy'] = (df['Sales'] > 0).astype(int)
else:
    raise ValueError("Target variable not found. Include 'Purchased' or 'Sales' column.")

y = df['WillBuy']

# Show class balance
plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Class Balance: Will Buy vs Will Not Buy")
plt.show()

# 5. Preprocessing

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)


# 6. Train Decision Tree with Hyperparameter Tuning

param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 7, None],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)
best_tree = grid_search.best_estimator_

print("\nBest Decision Tree Parameters:", grid_search.best_params_)


# 7. Compare with Random Forest

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


# 8. Evaluate Models

y_pred_tree = best_tree.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_tree))
print("\nClassification Report:\n", classification_report(y_test, y_pred_tree))

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))


# 9. ROC Curve

y_prob_tree = best_tree.predict_proba(X_test)[:,1]
y_prob_rf = rf_model.predict_proba(X_test)[:,1]
fpr_tree, tpr_tree, _ = roc_curve(y_test, y_prob_tree)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(8,6))
plt.plot(fpr_tree, tpr_tree, label=f"Decision Tree (AUC={auc(fpr_tree,tpr_tree):.2f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={auc(fpr_rf,tpr_rf):.2f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()


# 10. Visualize Decision Tree

plt.figure(figsize=(20,10))
plot_tree(best_tree, feature_names=features, class_names=['NoBuy','Buy'], filled=True)
plt.title("Decision Tree Visualization")
plt.show()

# 11. Feature Importance

importances = pd.Series(best_tree.feature_importances_, index=features).sort_values(ascending=False)
sns.barplot(x=importances, y=importances.index, palette="viridis")
plt.title("Feature Importance")
plt.show()

# 12. Summary Report

print("\nSUMMARY REPORT")
print(f"Total Records: {df.shape[0]}")
print(f"Features Used: {features}")
print(f"Best Decision Tree Parameters: {grid_search.best_params_}")
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_tree):.4f}")
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Most Influential Feature: {importances.index[0]} ({importances.iloc[0]:.4f})")
