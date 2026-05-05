import pandas as pd
import numpy as np 
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

class DemandModel:
    def __init__(self,input,output):
        self.model = None

    def train(self,input,output):

        x_train,x_test,y_train,y_test = train_test_split(
            input,output,
            test_size=0.2,
            random_state=42)

        self.model = XGBRegressor(
            n_estimators=200,
            learning_rate=00.5,
            max_depth=6
        )

        self.model.fit(x_train,y_train)

        preds = self.model.predict(x_test)

        error = mean_absolute_error(y_test,preds)

        print(f"📊 Demand Model MAE: {error}")
        return x_test,y_test
    
    def predict(self,x_test):
        return self.model.predict(x_test)

    def save(self,path):
        joblib.dump(self.model,path)

    def load(self,path):

        try:
            self.model = joblib.load(path)
            print("✅ Model loaded")

        except Exception as e:
            print(f"❌Failed to load model: {e}")
            self.model = None

        finally:
            print("📦 load() excuted")