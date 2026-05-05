import pandas as pd

class RiskFeature:
       def __init__(self,data):
              self.data = data
              self.feature_risk = [
            "predicted_demand",
            "velocity","trend",
            "margin",
            "current_stok"
            ]
       
       def input_output(self):
              input = self.data[self.feature_risk]
              output = ["risk"]
              return input,output