# 🤖 AI-Based Data Classification Using Machine Learning

### Intelligent CSV Data Classification System

## 🔗 Project Repository
**GitHub Link:** https://github.com/siddhipawar660/AI-Data-Classification

## 📌 About The Project
AI-Based Data Classification is a Machine Learning project developed using Python. It allows users to upload CSV datasets and classify data into predefined categories using a Random Forest Classification algorithm.

The system performs data preprocessing, handles missing values, converts categorical features, trains a machine learning model, and evaluates its performance.

## ✨ Features
- CSV Dataset Upload
- Data Cleaning and Preprocessing
- Missing Value Handling
- Categorical Data Encoding
- Feature Selection
- Random Forest Classification
- Automatic Data Classification
- Model Accuracy Evaluation
- Classification Report
- Prediction Results Display

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML5
- CSS3
- Joblib
- Machine Learning

## 📂 Project Structure

```text
AI_Data_Classification/
│
├── app.py
├── train_model.py
├── preprocessing.py
├── requirements.txt
│
├── dataset/
│   └── data.csv
│
├── models/
│   ├── classification_model.pkl
│   ├── encoder.pkl
│   ├── features.pkl
│   └── imputer.pkl
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

## ⚙️ Installation & Setup

**1. Clone the Repository**

```bash
git clone https://github.com/siddhipawar660/AI-Data-Classification.git
```

**2. Open Project Folder**

```bash
cd AI-Data-Classification
```

**3. Create Virtual Environment**

```bash
python -m venv .venv
```

**4. Activate Environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install Dependencies**

```bash
pip install -r requirements.txt
```

**6. Run Application**

```bash
python app.py
```

**7. Open Browser**

```text
http://127.0.0.1:5000
```

## 🚀 How It Works

1. Upload a CSV dataset.
2. Enter the target column name.
3. Click on Classify Data.
4. The machine learning model trains on the uploaded data.
5. View model accuracy and prediction results.

## 📊 Machine Learning Algorithm

**Random Forest Classifier**

Model performance is evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 👩‍💻 Developer

**Siddhi Pawar**

GitHub: https://github.com/siddhipawar660

---

⭐ If you find this project useful, feel free to explore the repository and give it a star!