
import numpy as np

def add_features(data):

    data = data.copy()

    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["NumberOfServices"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["AverageMonthlySpend"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    data["IsNewCustomer"] = (
        data["tenure"] <= 12
    ).astype(int)

    data["HasLongTermContract"] = (
        data["Contract"] != "Month-to-month"
    ).astype(int)

    return data
