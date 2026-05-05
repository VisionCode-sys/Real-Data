import pandas as pd
import numpy as np

class FeatureEngine:
    def __init__(self,data):
        self.data = data
    
    def compute_profit(self):
        self.data["profit"] = (self.data["price"] - self.data["cost"]) * self.data["quantity"]
        return self.data
    
    def compute_margin(self):
        self.data["margin"] = (self.data["price"] - self.data["cost"]) / self.data["price"]
        return self.data
    
    def compute_velocity(self):
        velocity = self.data.groupby("product_id")["quantity"].sum() / self.data.groupby("product_id")["day"].nunique()
        self.data = self.data.merge(velocity.rename("velocity"), on="product_id")
        return self.data
        
    def compute_trend(self):
        trend = self.data.groupby("product_id")["quantity"].apply(
            lambda x: x.pct_change().mean()
        )
        self.data = self.data.merge(trend.rename("trend"),on="product_id")
        return self.data
    
    def compute_seasonality(self):
        self.data["seasonality"] = self.data["day"] % 7
        return self.data
    
    def build_features(self):
        self.data = self.compute_profit()
        self.data = self.compute_margin()
        self.data = self.compute_velocity()
        self.data = self.compute_trend()
        self.data = self.compute_seasonality()
        return self.data