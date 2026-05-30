# ==========================================
# SALES PREDICTION USING MACHINE LEARNING
# Oasis Infobyte - Task 5
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ==========================================
# CREATE OUTPUT FOLDER
# ==========================================

output_folder = "Output"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

print(f"'{output_folder}' folder created successfully!")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("D:\Oasis Internship 2026\Sales-Prediction\Advertising.csv")

print("\nFirst 5 Rows:")
print(df.head())

# Save Dataset Preview
with open(os.path.join(output_folder, "dataset_preview.txt"), "w") as f:
    f.write(str(df.head()))

# ==========================================
# DATASET INFORMATION
# ==========================================

info_path = os.path.join(output_folder, "dataset_info.txt")

with open(info_path, "w") as f:
    df.info(buf=f)

print("\nDataset Info Saved!")

# ==========================================
# MISSING VALUES
# ==========================================

missing_values = df.isnull().sum()

print("\nMissing Values:")
print(missing_values)

missing_values.to_csv(
    os.path.join(output_folder, "missing_values.csv")
)

# ==========================================
# STATISTICAL SUMMARY
# ==========================================

summary = df.describe()

print("\nStatistical Summary:")
print(summary)

summary.to_csv(
    os.path.join(output_folder, "statistical_summary.csv")
)

# ==========================================
# PAIRPLOT
# ==========================================

sns.pairplot(df)
plt.savefig(
    os.path.join(output_folder, "pairplot.png")
)
plt.close()

print("Pairplot Saved!")

# ==========================================
# CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.savefig(
    os.path.join(output_folder, "correlation_heatmap.png")
)

plt.close()

print("Heatmap Saved!")

# ==========================================
# FEATURE SELECTION
# ==========================================

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# MODEL TRAINING
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

evaluation_results = f"""
MODEL EVALUATION RESULTS
========================

MAE  : {mae}
MSE  : {mse}
RMSE : {rmse}
R2 Score : {r2}
"""

print(evaluation_results)

with open(
    os.path.join(output_folder, "model_evaluation.txt"),
    "w"
) as f:
    f.write(evaluation_results)

# ==========================================
# ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.savefig(
    os.path.join(output_folder,
                 "actual_vs_predicted.png")
)

plt.close()

print("Prediction Graph Saved!")

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(
    model,
    open(
        os.path.join(output_folder, "sales_model.pkl"),
        "wb"
    )
)

print("Model Saved!")

# ==========================================
# SAMPLE PREDICTION
# ==========================================

sample_data = [[230.1, 37.8, 69.2]]

prediction = model.predict(sample_data)

prediction_text = f"""
Sample Input:
TV = 230.1
Radio = 37.8
Newspaper = 69.2

Predicted Sales:
{prediction[0]}
"""

print(prediction_text)

with open(
    os.path.join(output_folder,
                 "sample_prediction.txt"),
    "w"
) as f:
    f.write(prediction_text)

# ==========================================
# SAVE PREDICTIONS CSV
# ==========================================

results_df = pd.DataFrame({
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

results_df.to_csv(
    os.path.join(output_folder,
                 "predictions.csv"),
    index=False
)

print("\nPredictions CSV Saved!")

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("All outputs saved in Output Folder")
print("===================================")