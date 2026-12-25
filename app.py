
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

UPLOAD_FOLDER = "dataset"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():

    try:
        file = request.files.get("file")
        target = request.form.get("target")

        if not file or file.filename == "":
            return render_template(
                "index.html", error="Please upload CSV file."
            )

        if not file.filename.lower().endswith(".csv"):
            return render_template(
                "index.html", error="Only CSV files are allowed."
            )

        data = pd.read_csv(file)

        if target not in data.columns:
            return render_template(
                "index.html", error="Invalid target column."
            )

        if len(data) < 10:
            return render_template(
                "index.html", error="Upload at least 10 rows."
            )

        data = data.dropna(subset=[target])

        X = data.drop(columns=[target])
        y = data[target]

        if y.nunique() < 2:
            return render_template(
                "index.html", error="Target needs at least 2 classes."
            )

        X = pd.get_dummies(X)

        imputer = SimpleImputer(strategy="median")
        X = imputer.fit_transform(X)

        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

        counts = pd.Series(y).value_counts()

        if counts.min() < 2:
            return render_template(
                "index.html",
                error="Each class needs at least 2 rows."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results = []

        for actual, predicted in zip(y_test, predictions):
            results.append({
                "actual": encoder.inverse_transform([actual])[0],
                "predicted": encoder.inverse_transform([predicted])[0]
            })

        return render_template(
            "index.html",
            accuracy=round(accuracy * 100, 2),
            results=results,
            rows=len(data),
            classes=list(encoder.classes_),
            columns=list(data.columns)
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
