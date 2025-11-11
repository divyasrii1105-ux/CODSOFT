import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("Titanic-Dataset.csv")
print("✅ Dataset loaded successfully!\n")

print(df.head())

print("\nMissing Values in Each Column:\n")
print(df.isnull().sum())

df["Age"].fillna(df["Age"].median(), inplace=True)

df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

df.drop(columns=["Cabin"], inplace=True, errors="ignore")

df.drop(columns=["PassengerId", "Name", "Ticket"], inplace=True, errors="ignore")

label = LabelEncoder()
df["Sex"] = label.fit_transform(df["Sex"])
df["Embarked"] = label.fit_transform(df["Embarked"])

print("\n✅ Data after encoding:\n")
print(df.head())

X = df.drop("Survived", axis=1)   
y = df["Survived"]                

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\n✅ Model training completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n🎯 Model Accuracy:", round(accuracy * 100, 2), "%")

print("\n📘 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📗 Classification Report:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(8, 5))
feat_imp = pd.Series(model.feature_importances_, index=X.columns)
feat_imp.nlargest(10).plot(kind="barh", color="skyblue")
plt.title("Top Feature Importances Affecting Survival")
plt.xlabel("Importance Score")
plt.ylabel("Feature Name")
plt.tight_layout()
plt.show()

print("\n✅ Titanic Survival Prediction project completed successfully!")