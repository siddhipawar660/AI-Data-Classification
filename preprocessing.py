
import pandas as pd
from sklearn.impute import SimpleImputer

def preprocess_data(data, target_column):

    # Separate features and target
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Convert categorical columns
    X = pd.get_dummies(X)

    # Handle missing values
    imputer = SimpleImputer(strategy="median")

    X = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )

    return X, y, imputer

