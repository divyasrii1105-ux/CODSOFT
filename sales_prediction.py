import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n Loading the dataset...")

df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Task1\advertising.csv")

print("\n First 5 rows of data:")
print(df.head())

print("\n🔍 Checking for missing values...")
print(df.isnull().sum())

X = df[['TV', 'Radio', 'Newspaper']]

y = df['Sales']

print("\n Splitting dataset into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n Training the machine learning model (Linear Regression)...")
model = LinearRegression()
model.fit(X_train, y_train)

print("\n✅ Model training completed!")

print("\n Making predictions on test data...")
y_pred = model.predict(X_test)

print("\n📈 Model Evaluation:")
print("📌 Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("📌 Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("📌 R² Score (Accuracy):", r2_score(y_test, y_pred))

print("\n Example Prediction:")
sample = pd.DataFrame({
    'TV': [150],
    'Radio': [20],
    'Newspaper': [15]
})

predicted_sales = model.predict(sample)[0]
print(f" Predicted Sales for TV=150, Radio=20, Newspaper=15 → {predicted_sales:.2f} units")

print("\n Sales Prediction Project Completed Successfully!")
