# student_performance_predictor.py

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def generate_data():
    np.random.seed(42)
    size = 200
    data = {
        'past_grades': np.random.uniform(40, 100, size),
        'attendance': np.random.uniform(60, 100, size),
        'engagement_score': np.random.uniform(0, 1, size),
        'study_hours_per_week': np.random.uniform(5, 25, size),
        'parent_education_level': np.random.randint(0, 3, size)
    }
    df = pd.DataFrame(data)
    df['performance_score'] = (
        0.3 * df['past_grades'] +
        0.2 * df['attendance'] +
        0.25 * df['engagement_score'] * 100 +
        0.15 * df['study_hours_per_week'] * 4 +
        0.1 * df['parent_education_level'] * 10 +
        np.random.normal(0, 5, size)
    )
    df.to_csv("sample_data.csv", index=False)
    return df

def train_model(df):
    X = df.drop("performance_score", axis=1)
    y = df["performance_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, "student_performance_model.pkl")

    predictions = model.predict(X_test)
    print("MSE:", mean_squared_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

def main():
    df = generate_data()
    train_model(df)

if __name__ == "__main__":
    main()
