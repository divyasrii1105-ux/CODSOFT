import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Task1\IMDb Movies India.csv", encoding='latin1')
print("✅ Data Loaded Successfully!\n")
print(df.head())

print("\n🔍 Dataset Info:")
print(df.info())

print("\nMissing Values per Column:\n", df.isnull().sum())
drop_cols = ['Poster_Link', 'Overview', 'Release_Date']
df = df.drop([col for col in drop_cols if col in df.columns], axis=1)

df = df.dropna(subset=['Rating'])  # target column must not have NaN

categorical_cols = df.select_dtypes(include=['object']).columns
print("\nCategorical Columns:", categorical_cols.tolist())

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

y = df['Rating']
X = df.drop('Rating', axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("\n📊 Model Performance Comparison:")
print(f"Linear Regression -> R²: {r2_score(y_test, lr_preds):.3f}, RMSE: {np.sqrt(mean_squared_error(y_test, lr_preds)):.3f}")
print(f"Random Forest     -> R²: {r2_score(y_test, rf_preds):.3f}, RMSE: {np.sqrt(mean_squared_error(y_test, rf_preds)):.3f}")

feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = feature_importances.nlargest(10)

plt.figure(figsize=(8,5))
top_features.plot(kind='barh', color='skyblue')
plt.title("Top 10 Features Influencing Movie Ratings")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.show()

print("\n✅ Model training complete!")
print("The Random Forest model typically performs better for this task.")
