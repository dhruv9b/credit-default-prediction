import pandas as pd

from src.preprocessing.split_data import split_data
from src.models.logistic_regression.logistic_regression import logistic_model


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    logistic_model.fit(X_train, y_train)
    print("LOGISTIC REGRESSION TRAINING")
    print("=" * 40)
    print("Training completed.")
    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples:", len(X_test))
    print("\nNumber of learned coefficients:",
          len(logistic_model.named_steps["classifier"].coef_[0]))
    print("Intercept:",
          logistic_model.named_steps["classifier"].intercept_[0])
    print("\nModel classes:",
          logistic_model.named_steps["classifier"].classes_)


if __name__ == "__main__":
    main()
