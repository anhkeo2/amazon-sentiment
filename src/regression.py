import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

def run_regression_pipeline(df):
    # 1. Chuẩn bị dữ liệu (Giả định cột sentiment chính là label rating hoặc bạn dùng cột overall gốc)
    # Ở bước 2 ta đã có sentiment (0/1). Để làm hồi quy đúng nghĩa, ta cần điểm rating 1-5.
    # Nếu dataset chỉ có 0/1, ta sẽ dự đoán xác suất. 
    # Nếu bạn còn giữ cột 'label' gốc (1, 2), ta sẽ dự đoán nó.
    
    tfidf = TfidfVectorizer(max_features=2000, stop_words='english')
    X = tfidf.fit_transform(df['cleaned_review'])
    y = df['sentiment'].values # Hoặc df['rating'] nếu có
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Baseline Model: Ridge Regression (Nhanh, hiệu quả với dữ liệu văn bản)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    
    # 3. Strong Model: SVR (Support Vector Regression)
    svr = SVR(kernel='linear', C=1.0)
    svr.fit(X_train, y_train)
    y_pred_svr = svr.predict(X_test)
    
    # 4. Đánh giá bằng MAE và RMSE
    metrics = {
        "Ridge": {
            "MAE": mean_absolute_error(y_test, y_pred_ridge),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred_ridge))
        },
        "SVR": {
            "MAE": mean_absolute_error(y_test, y_pred_svr),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred_svr))
        }
    }
    
    return metrics, y_test, y_pred_svr