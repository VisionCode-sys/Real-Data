import pandas as pd

class DemandFeature:
    def __init__(self,):
        self.feature_demand = ["price","margin","velocity","trend","seasonality"]
    
    def input_output(self,data):
        input = data[self.feature_demand]
        output = data[self.feature_demand]
        return input,output
