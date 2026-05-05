from features.feature_engineering import build_features
from models.risk_model import RiskModel
from models.demand_model import DemandModel
from features.risk_feature import RiskFeature
from features.demand_feature import DemandFeature

class TrainPipeline:
   def __init__(self,data_source):
       self.demand_feature = DemandFeature(data_source)
       self.demand_feature = RiskFeature(data_source)
       self.demand_model = None
       self.risk_model = None       
    
   def train(self,name_model="model-demand" or "model-risk"):
     if name_model == "model-demand":
          self.model = DemandModel()
          x_test = self.model.train()
          pred = self.model.predict(x_test)
          return self.demand_model,pred
     if name_model == "model-risk":
          self.risk_model = RiskModel()
          x_test = self.risk_model.train()
          pred = self.risk_model.predict(x_test)
          return self.risk_model,pred
     else:
          print("error This model is not exist")
    
   def save_model(self):
        self.demand_model.save("artifacts\models\demand_model.pkl")
        self.risk_model.save("artifacts\models\risk_model.pkl")
    
   def run(self):

        self.train(name_model="model-demand")

        self.train(name_model="model-risk")

        self.save_model()

        print("✅ Training completed")