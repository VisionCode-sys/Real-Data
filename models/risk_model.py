import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class RiskModel:
    def __init__(self):
        self.model = None

    def train(self,input,output):

        x_train,x_test,y_train,y_test = train_test_split(
            input,output,test_size=0.2,random_state=42
        )

        self.model = XGBClassifier()

        self.model.fit(x_train,y_train)

        preds = self.model.predict_proba(x_test)

        print("Risk Accuracy",accuracy_score(y_test,preds))
        return x_test

    def predict(self,x_test):
        return self.model.predict_proba(x_test)

    def save(self,path):
        joblib.dump(self.model,path)

    def load(self,path):
        
        try:
            import joblib
            self.model = joblib.load(path)
            print("Model loaded")
        except Exception as e:
            print(f"failed to load model {e}")

        finally:
            print("load() executed")