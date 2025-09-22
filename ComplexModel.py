import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.ensemble import RandomForestClassifier

# Load Dataset (Wine Quality)
inp = int(input("Please choose red wine (1) or white wine (2): "))
wine_type = None

if inp == 1:
    wine_type = "RedWine"
    df = pd.read_csv("data/winequality-red.csv", sep=";")
elif inp == 2:
    wine_type = "WhiteWine"
    df = pd.read_csv("data/winequality-white.csv", sep=";")
else:
    print("Invalid choice. Exiting...")
    exit()

# Binary classification: good (quality >= 6) vs bad (quality < 6)
df["label"] = (df["quality"] >= 6).astype(int)
X = df.drop(["quality", "label"], axis=1).values
y = df["label"].values

# Train/Test Split + Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Evaluation
y_pred = rf_model.predict(X_test)
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Visualizations
# 1. Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Bad", "Good"], yticklabels=["Bad", "Good"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix Heatmap (Random Forest - {wine_type})")
plt.savefig(f"out/{wine_type}_RF_Confusion_Matrix.png")
plt.show()

# 2. ROC Curve + AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color="blue", label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], color="red", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (Random Forest - {wine_type})")
plt.legend()
plt.savefig(f"out/{wine_type}_RF_ROC_Curve.png")
plt.show()

# 3. Feature Correlation Heatmap (dataset-level)
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title(f"Feature Correlation Heatmap ({wine_type})")
plt.savefig(f"out/{wine_type}_RF_Feature_Correlation.png")
plt.show()

# 4. Feature Importances (from RF model)
feature_names = df.drop(["quality", "label"], axis=1).columns
importances = rf_model.feature_importances_

plt.figure(figsize=(10, 5))
sns.barplot(x=feature_names, y=importances)
plt.xticks(rotation=45)
plt.title(f"Feature Importances (Random Forest - {wine_type})")
plt.ylabel("Importance")
plt.savefig(f"out/{wine_type}_RF_Feature_Importances.png")
plt.show()

# Predict on a "Made Up Wine"
print("Testing on made-up wine sample...")
new_wine = np.array([[10.8, 0.3, 0.74, 2.6, 0.095,
                     9, 28, 0.9994, 3.2, 0.77, 4.0]])

new_wine_scaled = scaler.transform(new_wine)
prediction = rf_model.predict(new_wine_scaled)[0]

if prediction == 1:
    print("Good Wine 🍷")
else:
    print("Bad Wine 🍷")
