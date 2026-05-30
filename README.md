# 📈 Sales Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on predicting product sales based on advertising expenditures across different media platforms such as TV, Radio, and Newspaper. By analyzing historical advertising data and applying Machine Learning techniques, the model can estimate future sales and help businesses make data-driven marketing decisions.

This project was completed as **Task 5** of the **Data Science Internship at Oasis Infobyte**.

---

## 🎯 Objective

The goal of this project is to build a Machine Learning model that predicts sales based on advertising budgets spent on:

- 📺 TV Advertising
- 📻 Radio Advertising
- 📰 Newspaper Advertising

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Pickle

---

## 📂 Project Structure

```text
Sales-Prediction/
│
├── advertising.csv
├── sales_prediction.py
├── README.md
│
└── Output/
    ├── dataset_preview.txt
    ├── dataset_info.txt
    ├── missing_values.csv
    ├── statistical_summary.csv
    ├── pairplot.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    ├── predictions.csv
    ├── model_evaluation.txt
    ├── sample_prediction.txt
    └── sales_model.pkl
```

---

## 🔍 Project Workflow

### 1️⃣ Data Collection
- Load the advertising dataset.
- Explore dataset structure and features.

### 2️⃣ Data Analysis
- Check for missing values.
- Generate statistical summaries.
- Analyze relationships between variables.

### 3️⃣ Data Visualization
- Pairplot visualization.
- Correlation heatmap.

### 4️⃣ Model Building
- Feature Selection
- Train-Test Split
- Linear Regression Model Training

### 5️⃣ Model Evaluation
The model is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 6️⃣ Sales Prediction
Predict future sales based on advertising budgets.

### 7️⃣ Model Saving
The trained model is saved using Pickle for future use.

---

## 📊 Visualizations Generated

### Correlation Heatmap
Shows relationships between advertising channels and sales.

### Pairplot
Provides insights into feature distributions and correlations.

### Actual vs Predicted Sales
Compares model predictions with actual sales values.

---

## 🚀 How to Run

### Clone Repository

```bash
git clone <your-repository-link>
```

### Navigate to Project Folder

```bash
cd Sales-Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python sales_prediction.py
```

---

## 📈 Machine Learning Model

**Algorithm Used:**
- Linear Regression

The model learns the relationship between advertising spending and sales to make accurate predictions.

---

## 💡 Key Learning Outcomes

- Data Cleaning and Exploration
- Data Visualization
- Correlation Analysis
- Machine Learning Model Development
- Model Evaluation Techniques
- Real-World Business Prediction Problems

---

## 🎓 Internship Details

**Internship:** Data Science Internship

**Organization:** Oasis Infobyte

**Task:** Task 5 - Sales Prediction Using Python

---

## 👩‍💻 Author

**Pallavi P**
