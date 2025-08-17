import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score

def train_linear_regression(data, scp_or_sdwp):
    X = data.iloc[:, :-2]
    y = data.iloc[:, -scp_or_sdwp]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = np.nan_to_num(model.predict(X_test))

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])

    print(f"Mean Squared Error (MSE): {mse}")
    print(f"Root Mean Squared Error (RMSE): {rmse}")
    print(f"Mean Absolute Error (MAE): {mae}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape * 100:.2f}%")
    print(f"R^2 Score: {r2}")
    print(coefficients)

    return model, mse, rmse, mae, mape, r2, coefficients

if __name__ == "__main__":
   
    file_path = "Data.xlsx"
    data = pd.read_excel(file_path)

    print(f"\033[94m•{'~~' * 5} Linear Regression •{'~~' * 5}\033[0m")

    #SCP
    print(f"\033[95m{'*' * 5} ~~~ SCP ~~~ {'*' * 5}\033[0m")
    train_linear_regression(data, 1) 
    
    #SDWP
    print(f"\033[95m{'*' * 5} ~~~ SDWP ~~~ {'*' * 5}\033[0m")
    train_linear_regression(data, 2)  
