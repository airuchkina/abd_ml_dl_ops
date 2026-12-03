
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold
import os
import pickle
import boto3
from sklearn.model_selection import train_test_split


S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"

ACCESS_KEY = os.environ["AWS_ACCESS_KEY_ID"] 
KEY_ID = os.environ["AWS_SECRET_ACCESS_KEY"]

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=KEY_ID,
    region_name="ru-central1",
)

def read_s3_csv(bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])

df = read_s3_csv(S3_BUCKET, S3_KEY)

def add_dist_to_center(df):
    df = df.copy()
    df["dist_to_center"] = np.sqrt((df["latitude"] - 51.5074) ** 2 + (df["longitude"] + 0.1278) ** 2)
    return df

num_features = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
cat_features = ["neighbourhood_cleansed", "property_type", "room_type"]

model = TransformedTargetRegressor(
    regressor=Pipeline([
        ("features", FunctionTransformer(add_dist_to_center)),
        ("prep", ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),]), num_features),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
            ]), cat_features),])),
        ("reg", Ridge(alpha=10.0, random_state=42)),]),
    func=np.log1p,
    inverse_func=np.expm1,
)
X = df[num_features + cat_features]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)
y_pred_test = model.predict(X_test)

OUTPUT_PATH = "/models/model.pkl"
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(model, f)
print(f"Pipeline сохранён в {OUTPUT_PATH}")