import pandas as pd

df = pd.read_csv("AIML Dataset.csv")
print(df.shape)
print(df.head())
print("----- How many frauds? -----")
print(df["isFraud"].value_counts())
print(df["isFraud"].value_counts(normalize=True) * 100)
print("----- Fraud by transaction type -----")
print(df.groupby("type")["isFraud"].sum())
print("----- Is the sender's account emptied? -----")
fraud = df[df["isFraud"] == 1]
emptied = (fraud["newbalanceOrig"] == 0).mean() * 100
print("% of frauds where sender balance became 0:", round(emptied, 1))
import matplotlib.pyplot as plt

df.groupby("type")["isFraud"].sum().plot(kind="bar", color="crimson")
plt.title("Number of frauds by transaction type")
plt.ylabel("Number of frauds")
plt.show()
print("----- STEP 8: Preparing data -----")

# 1. Keep only TRANSFER and CASH_OUT rows
data = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

# 2. New columns: how much money moved
data["balanceDiffOrig"] = data["oldbalanceOrg"] - data["newbalanceOrig"]
data["balanceDiffDest"] = data["newbalanceDest"] - data["oldbalanceDest"]

# 3. Turn the type word into a number: TRANSFER = 1, CASH_OUT = 0
data["type"] = (data["type"] == "TRANSFER").astype(int)

# 4. X = the clues, y = the answer (fraud or not)
X = data.drop(columns=["isFraud", "isFlaggedFraud", "nameOrig", "nameDest", "step"])
y = data["isFraud"]

print("Rows and columns of clues:", X.shape)
print(X.head())
print("Frauds in this smaller data:", y.sum())
#print("----- STEP 9: Training the model -----")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

# 1. Split: 70% to learn from, 30% to test on
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

print("Training rows:", len(X_train), " Testing rows:", len(X_test))

# 2. Build the model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000))

# 3. Train it (this can take 1-3 minutes, please wait)
model.fit(X_train, y_train)
print("Training finished!")

# 4. Test it on the 30% it has never seen
y_pred = model.predict(X_test)

print("----- Confusion matrix -----")
print(confusion_matrix(y_test, y_pred))
print("----- Report -----")
print(classification_report(y_test, y_pred, digits=3))
print("----- Saving the model -----")
import joblib
joblib.dump(model, "fraud_model.pkl")
print("Model saved as fraud_model.pkl")
