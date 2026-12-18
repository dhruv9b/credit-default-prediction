import pandas as pd
import numpy as np

from src.preprocessing.split_data import split_data
from src.models.logistic_regression.logistic_regression import logistic_model


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    logistic_model.fit(X_train, y_train)
    classifier = logistic_model.named_steps["classifier"]
    preprocessor = logistic_model.named_steps["preprocessing"]
    feature_names = preprocessor.named_steps["encoding_scaling"].get_feature_names_out()
    coefficients = classifier.coef_[0]
    odds_ratios = np.exp(coefficients)
    results = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Odds_Ratio": odds_ratios
    })
    results = results.sort_values(
        by="Coefficient",
        ascending=False
    )
    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print("=" * 70)
    print(results.to_string(index=False))
    print("\nTOP 10 POSITIVE COEFFICIENTS")
    print("=" * 70)
    print(results.head(10).to_string(index=False))
    print("\nTOP 10 NEGATIVE COEFFICIENTS")
    print("=" * 70)
    print(results.tail(10).sort_values(
        by="Coefficient"
    ).to_string(index=False))


if __name__ == "__main__":
    main()
