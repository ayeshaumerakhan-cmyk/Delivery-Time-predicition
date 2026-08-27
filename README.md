# 🚚 Delivery Time Prediction using Machine Learning

A Machine Learning project that predicts the estimated delivery time based on delivery-related features.

This project was built as a beginner-friendly ML project to understand the complete machine learning workflow — from preparing a dataset and training a model to evaluating, saving, loading, and testing the trained model.

## 📌 Project Overview

The goal of this project is to build a machine learning model that can predict delivery time.

The project includes:

* Data preprocessing
* Exploratory data analysis
* Feature selection
* Model training
* Model evaluation
* Saving the trained model
* Loading the trained model
* Making predictions using Python/Flask

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Flask
* VS Code

## 📂 Project Structure

```text
Delivery-Time-Prediction/
│
├── app.py
├── delivery_time_model.pkl
├── delivery_time.csv
├── train_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Machine Learning Workflow

The project follows these main steps:

1. Load the delivery dataset
2. Clean and preprocess the data
3. Select the required features
4. Split the data into training and testing sets
5. Train the Machine Learning model
6. Evaluate the model
7. Save the trained model using Joblib
8. Load the saved model
9. Test the model and generate delivery-time predictions

## 📊 Model Performance

The trained model was evaluated using three common regression metrics:

| Metric                         | Score |
| ------------------------------ | ----: |
| Mean Absolute Error (MAE)      | 11.82 |
| Root Mean Squared Error (RMSE) | 14.15 |
| R² Score                       |  0.69 |

### What these results mean

* **MAE: 11.82** — On average, the model's prediction differs from the actual delivery time by about 11.82 units of the target variable.
* **RMSE: 14.15** — Measures prediction error while giving more weight to larger errors.
* **R² Score: 0.69** — The model explains approximately 69% of the variation in delivery time in the test data.

## 💾 Trained Model

After training, the model was saved as:

```text
delivery_time_model.pkl
```

The saved model can be loaded later without training the model again.

## 🌐 Flask Application

A Flask application was created in `app.py` to load the trained model and use it for predictions.

The application demonstrates how a trained Machine Learning model can be integrated into a Python backend.

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```

### 2. Open the project folder

```bash
cd Delivery-Time-Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Flask application

```bash
python app.py
```

The application can then be tested locally.

## 📚 What I Learned

Through this project, I learned:

* How to work with a real-world style dataset
* How to preprocess data for Machine Learning
* How to train a regression model
* How to evaluate model performance
* How to save and load ML models using Joblib
* How to use Flask with a Machine Learning model
* How to organize and publish an ML project on GitHub

## 🚀 Future Improvements

Some possible improvements for this project are:

* Improve data preprocessing
* Experiment with different regression algorithms
* Perform hyperparameter tuning
* Improve model accuracy
* Add more relevant features
* Build a more user-friendly prediction interface
* Deploy the application online

## 👩‍💻 Author

**Ayesha Umera**

B.Tech – Artificial Intelligence & Machine Learning

---

⭐ If you find this project useful, feel free to explore the repository and give it a star!
