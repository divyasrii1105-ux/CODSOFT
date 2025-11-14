import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("📥 Loading Dataset...")
df = pd.read_csv("IRIS.csv") 

print("\n🔍 First 5 rows of data:")
print(df.head())

print("\n🔧 Encoding species labels...")
label_encoder = LabelEncoder()
df['species'] = label_encoder.fit_transform(df['species'])

X = df.drop('species', axis=1)
y = df['species']

print("\n📊 Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n🤖 Training Logistic Regression model...")
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n📈 Model Evaluation")
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✔ Model Accuracy: {accuracy * 100:.2f}%")

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n📊 Displaying confusion matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Iris Flower Classification - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.show()

print("\n✅ Program finished successfully!")
