# 🏆 Gold Price Prediction using Machine Learning

Predict gold prices using historical financial market data with a **Random Forest Regressor**. This project provides an interactive **Streamlit web application** where users can enter financial indicators and receive predicted Gold ETF (GLD) prices in real time.

---

## 📌 Project Overview

Gold prices are influenced by multiple financial factors such as stock market indices, oil prices, silver prices, and currency exchange rates. This project leverages Machine Learning to analyze these relationships and accurately predict the **Gold ETF (GLD)** price.

The application is built using **Python**, **Scikit-learn**, and **Streamlit**, offering a simple and interactive interface for users.

---

## 🚀 Features

- 📊 Predict Gold (GLD) prices using Machine Learning
- 🤖 Random Forest Regression model
- 📈 Interactive Streamlit dashboard
- 📉 Correlation Heatmap
- 📊 Feature Importance Visualization
- 📋 Dataset Preview
- 📈 Actual vs Predicted Graph
- 📊 Model Performance Metrics
  - R² Score
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
- ⚡ Fast model loading using Streamlit caching

---

## 🗂️ Dataset

The dataset contains historical financial market data with the following features:

| Feature | Description |
|----------|-------------|
| Date | Trading Date |
| SPX | S&P 500 Index |
| USO | United States Oil Fund |
| SLV | Silver ETF |
| EUR/USD | Euro to US Dollar Exchange Rate |
| GLD | Gold ETF Price (Target Variable) |

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pillow

---

## 📁 Project Structure

```
Gold-Price-Prediction/
│
├── app.py
├── gld_price_data.csv
├── image.jpeg
├── requirements.txt
├── README.md
└── screenshots/
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/Gold-Price-Prediction.git
```

### Navigate to the Project

```bash
cd Gold-Price-Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

## 📈 Machine Learning Workflow

1. Load Dataset
2. Data Preprocessing
3. Feature Selection
4. Train-Test Split
5. Train Random Forest Regressor
6. Model Evaluation
7. Gold Price Prediction
8. Streamlit Deployment

---

## 📊 Model Evaluation

The model performance is evaluated using:

- ✅ R² Score
- ✅ Mean Absolute Error (MAE)
- ✅ Root Mean Squared Error (RMSE)

These metrics help measure the prediction accuracy and overall model performance.

---

## 📸 Application Preview

### Dashboard

> Add a screenshot of your Streamlit dashboard here.

```
screenshots/dashboard.png
```

### Prediction

> Add a prediction screenshot here.

```
screenshots/prediction.png
```

---

## 💡 Future Improvements

- Deploy on Streamlit Community Cloud
- Deploy on Render
- Add Plotly Interactive Charts
- Hyperparameter Tuning
- Cross Validation
- Real-Time Gold Price Integration
- Model Comparison (XGBoost, Linear Regression, Decision Tree)

---

## 👨‍💻 Author

**Nandish S**

Artificial Intelligence & Data Science Graduate

GitHub: https://github.com/Snandish27

LinkedIn: *(Add your LinkedIn Profile)*

---

## ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.

---

## 📜 License

This project is licensed under the MIT License.