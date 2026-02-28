import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.ensemble import GradientBoostingClassifier
import joblib


DATA_PATH = Path("data/netflix_customer_churn.csv")
MODEL_PATH = Path("models/model.joblib")


def main():
    df = pd.read_csv(DATA_PATH)

    y = df["churned"]

    # loại customer_id khỏi feature
    X = df.drop(columns=["churned", "customer_id"], errors="ignore")

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()
    print("cat_cols:", cat_cols)
    print("num_cols:", num_cols)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    model = GradientBoostingClassifier(random_state=42)

    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", model)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    print(classification_report(y_test, y_pred))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)


if __name__ == "__main__":
    main()