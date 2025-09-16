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

class LogisticRegression:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None
        self.losses = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for epoch in range(self.epochs):
            # forward
            linear = np.dot(X, self.w) + self.b
            y_pred = self.sigmoid(linear)

            # loss
            loss = -(1/n_samples) * np.sum(
                y*np.log(y_pred+1e-9) + (1-y)*np.log(1-y_pred+1e-9)
            )
            self.losses.append(loss)

            # gradients
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)

            # update
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # print progress occasionally
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

    def predict_proba(self, X):
        if self.w is None:
            raise ValueError("Model weights are not initialized. Fit the model before prediction.")
        return self.sigmoid(np.dot(X, self.w) + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ------------------------------
# Load Dataset (Wine Quality)
# ------------------------------
inp = int(input("Please choose red wine (1) or white wine (2). "))
wine_type = None

if inp == 1:
    wine_type = "RedWine"
    df = pd.read_csv("data/winequality-red.csv", sep=";")
elif inp == 2:
    wine_type = "WhiteWine"
    df = pd.read_csv("data/winequality-red.csv", sep=";")
else:
    print("Invalid Exiting...")
    exit()

# Binary classification: good (quality >= 6) vs bad (quality < 6)
df["label"] = (df["quality"] >= 6).astype(int)
X = df.drop(["quality", "label"], axis=1).values
y = df["label"].values
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------
# Train Scratch Logistic Regression
# ------------------------------
model = LogisticRegression(lr=0.1, epochs=1000)
model.fit(X_train, y_train)

# ------------------------------
# Evaluate
# ------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# ------------------------------
# Visualizations
# ------------------------------

# 1. Loss Curve
plt.figure()
plt.plot(model.losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title(f"Training Loss Curve ({wine_type})")
plt.savefig(f"out/{wine_type}_Loss_Curve.png")
plt.show()

# 2. Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Bad","Good"], yticklabels=["Bad","Good"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix Heatmap ({wine_type})")
plt.savefig(f"out/{wine_type}_Confustion_Matrix_Heatmap.png")
plt.show()

# 3. ROC Curve + AUC
y_pred_proba = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color="blue", label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1], color="red", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve ({wine_type})")
plt.legend()
plt.savefig(f"out/{wine_type}_ROC_Curve.png")
plt.show()

# 4. Feature Correlation Heatmap (dataset-level)
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title(f"Feature Correlation Heatmap ({wine_type})")
plt.savefig(f"out/{wine_type}_Feature_Weights_Correlation_Heatmap.png")
plt.show()

# 5. Feature Weights (from logistic regression)
feature_names = df.drop(["quality","label"], axis=1).columns
weights = model.w

plt.figure(figsize=(10,5))
sns.barplot(x=feature_names, y=weights)
plt.xticks(rotation=45)
plt.title(f"Feature Weights (Logistic Regression) ({wine_type})")
plt.ylabel("Weight Value")
plt.savefig(f"out/{wine_type}_Feature_Weights.png")
plt.show()

exit()

# Not run

print("Test wine")
new_wine = np.array([[10.8,0.3,0.74,2.6,0.095,
                     9,28,0.9994,3.2,0.77,4.0]])

new_wine_scaled = scaler.transform(new_wine)
prediction = model.predict(new_wine_scaled)[0]

if prediction == 1:
    print("Good Wine 🍷")
else:
    print("Bad Wine 🍷")
