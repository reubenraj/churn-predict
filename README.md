# 📊 Customer Churn Predictor

A machine learning web application that predicts the probability of a customer churning, built with Python, Scikit-learn, and Streamlit.

---

## 🎯 Project Overview & Motivation

Customer churn — when a customer stops using a product or service — is one of the most costly problems a SaaS business faces. Studies consistently show that **retaining an existing customer is 5x cheaper than acquiring a new one**.

The goal of this project is to give customer success teams a simple, data-driven tool to:
- Enter key customer details across 4 data categories
- Instantly receive a churn risk percentage
- Proactively intervene before a customer leaves

This project was built as part of a hands-on ML learning journey, going from raw CSV data to a fully working predictive web application — step by step.

---

## 🖥️ Features

- Clean, intuitive Streamlit web interface
- Covers 4 key churn signal categories: User Behavior, Account Info, Engagement, and Financial Data
- Real-time churn probability prediction (0–100%)
- Color-coded risk levels: 🟢 Low / 🟡 Medium / 🔴 High
- Trained on a realistic 500-customer synthetic dataset

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML Library | Scikit-learn |
| Data Handling | Pandas, NumPy |
| Model Persistence | Joblib |
| Web UI | Streamlit |

---

## 🧠 How the ML Model Works

### 1. The Data
The model was trained on a synthetic dataset of **500 customers** with 13 input features across 4 categories:

| Category | Features |
|---|---|
| User Behavior | Login frequency, features used, support tickets |
| Account Info | Subscription plan, tenure, company size |
| Engagement | Email open rate, in-app actions, onboarding completion |
| Financial | Billing issues, payment failures, upgrades, downgrades |

### 2. Data Preparation
- **Label Encoding** — Text columns (`subscription_plan`, `company_size`) were converted to numbers since ML models only understand numeric input
- **Dropped** `customer_id` — a label with no predictive value
- **Oversampling** — The dataset had a class imbalance (70% not churned vs 30% churned). We used oversampling to duplicate churned examples until both classes were equal, forcing the model to learn churn patterns more aggressively

### 3. The Model — Random Forest Classifier
We used a **Random Forest** — an ensemble of 200 decision trees that each vote on an outcome. The final prediction is the majority vote across all trees.

Key parameters:
```
n_estimators = 200   # Number of trees
max_depth    = 10    # Max depth per tree to prevent overfitting
random_state = 42    # For reproducibility
```

### 4. Model Performance

| Metric | Score |
|---|---|
| Overall Accuracy | 86% |
| Churner Precision | 86% |
| Churner Recall | 83% |
| F1 Score | 84% |

**Confusion Matrix:**
```
                  Predicted: No    Predicted: Yes
Actual: No            67 ✅               9 ❌
Actual: Yes           11 ❌              54 ✅
```

The model correctly identifies **83% of customers who will churn**, giving customer success teams enough time to intervene.

### 5. Prediction Output
The model uses `predict_proba()` to output a **probability between 0–100%** rather than a simple yes/no — giving teams a nuanced risk score to prioritize outreach.

---

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10 or higher
- pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/churn-predictor.git
cd churn-predictor
```

### Step 2 — Create a virtual environment
```bash
python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the model
```bash
python train.py
```
This will load the sample data, train the Random Forest model, and save it to the `model/` folder.

### Step 5 — Run the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
churn-predictor/
│
├── data/
│   └── churn_training_data.csv    # Sample training dataset (500 customers)
│
├── model/
│   ├── churn_model.pkl            # Trained Random Forest model
│   ├── le_plan.pkl                # Label encoder for subscription plan
│   └── le_size.pkl                # Label encoder for company size
│
├── app.py                         # Streamlit web application
├── train.py                       # Model training script
├── requirements.txt               # Python dependencies
└── README.md                      # You are here
```

---

## 📦 Requirements

```
pandas
scikit-learn
streamlit
joblib
numpy
```

---

## 🔮 Author

Built by **Reuben** — Senior Full-Stack Engineer & AI Specialist  
🌐 [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) | 💻 [GitHub](https://github.com/YOUR_USERNAME)

---

## 📌 Note on Data

The training data used in this project is **synthetic** — generated programmatically to simulate realistic customer behavior patterns. It is intended for demonstration and learning purposes. In a production environment, this would be replaced with real historical customer data from your CRM or data warehouse.
