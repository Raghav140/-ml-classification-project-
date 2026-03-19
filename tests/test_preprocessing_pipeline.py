import pandas as pd
from src.preprocessing import DataPreprocessor
from pathlib import Path


def test_preprocessing_fit_and_transform(tmp_path):
    df = pd.DataFrame(
        {
            "Gender": ["Male", "Female", None, "Male"],
            "Married": ["Yes", "No", "Yes", None],
            "Dependents": ["0", "1", "2", "3+"],
            "Education": ["Graduate", "Not Graduate", "Graduate", "Graduate"],
            "Self_Employed": ["No", "Yes", "No", "No"],
            "Property_Area": ["Urban", "Rural", "Semiurban", "Urban"],
            "ApplicantIncome": [5000, 3000, 7000, 6000],
            "CoapplicantIncome": [2000, 0, 1500, 1000],
            "LoanAmount": [150, 100, 200, 180],
            "Loan_Amount_Term": [360, 180, 360, 240],
            "Credit_History": [1, 0, 1, 1],
            "Loan_Status": ["Y", "N", "Y", "Y"],
        }
    )

    pre = DataPreprocessor()
    processed_fit = pre.preprocess_data(df, fit_encoders=True, fit_scaler=True, fit_imputers=True)
    assert not processed_fit.isnull().any().any()

    save_dir = tmp_path / "models"
    pre.save_preprocessors(str(save_dir))

    pre2 = DataPreprocessor()
    pre2.load_preprocessors(str(save_dir))
    processed_transform = pre2.preprocess_data(df, fit_encoders=False, fit_scaler=False, fit_imputers=False)
    assert processed_transform.shape[0] == df.shape[0]
    assert not processed_transform.isnull().any().any()
