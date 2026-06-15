# 🚗 Car Price Prediction with Machine Learning

## 📌 Project Overview

Car Price Prediction is a Machine Learning regression project that predicts the selling price of a used vehicle based on various features such as car model, manufacturing year, fuel type, transmission type, kilometers driven, ownership details, and present price.

This project demonstrates the complete machine learning workflow including data preprocessing, feature engineering, model training, evaluation, visualization, and model deployment preparation.

---

## 🎯 Objective

To build a regression model capable of accurately predicting used car prices using historical vehicle data.

---

## 📂 Dataset

Dataset contains information about:

* Car Name
* Year
* Selling Price (Target Variable)
* Present Price
* Driven Kilometers
* Fuel Type
* Selling Type
* Transmission
* Owner

Target Column:

```text
Selling_Price
```

---

## 🛠 Technologies Used

### Python

Main programming language used for implementation.

### Pandas

Used for:

* Loading datasets
* Data cleaning
* Data manipulation

### NumPy

Used for:

* Numerical operations
* Mathematical calculations

### Matplotlib

Used for:

* Data visualization
* Plot generation

### Scikit-Learn

Used for:

* Data preprocessing
* Train-test splitting
* Regression model training
* Model evaluation

### Pickle

Used for:

* Saving trained ML model

---

## 📁 Project Structure

```plaintext
Car_Price_Prediction/
│
├── car_price_prediction.py
├── car_data.csv
├── actual_vs_predicted.png
├── car_price_model.pkl
├── requirements.txt
└── README.md
```

---

## ⚙ Installation

Clone repository:

```bash
git clone YOUR_REPOSITORY_LINK
```

Move into project:

```bash
cd Car_Price_Prediction
```

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## ▶ Running the Project

Execute:

```bash
python car_price_prediction.py
```

---

## 🔄 Machine Learning Workflow

### 1. Load Dataset

Import CSV dataset using Pandas.

### 2. Data Preprocessing

* Handle missing values
* Encode categorical variables

### 3. Feature Engineering

Create additional features:

* Car Age

### 4. Data Splitting

Split dataset into:

* Training Set
* Testing Set

### 5. Model Training

Train model using:

```text
Random Forest Regressor
```

### 6. Prediction

Generate selling price predictions.

### 7. Model Evaluation

Evaluate using:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

### 8. Save Model

Export trained model as:

```text
car_price_model.pkl
```

---

## 📊 Expected Output

```plaintext
Dataset Loaded Successfully

Model Training Completed

===== RESULTS =====

MAE : 0.74
MSE : 1.85
RMSE: 1.36
R2 Score: 0.95

Model Saved Successfully
```

---

## 📈 Output Files

```plaintext
actual_vs_predicted.png
car_price_model.pkl
```

---

## 💡 Future Improvements

* Hyperparameter tuning
* Web deployment using Streamlit
* Deep Learning comparison
* Real-time prediction API
* Interactive dashboard

---

## 📚 Learning Outcomes

Through this project, learned:

* Machine Learning Regression
* Data Preprocessing
* Feature Engineering
* Model Evaluation
* Data Visualization
* Model Serialization

---

## 👨‍💻 Author

Developed as part of Machine Learning Internship Project.

Task: Car Price Prediction with Machine Learning
