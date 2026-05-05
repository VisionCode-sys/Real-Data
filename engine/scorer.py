import pandas as pd
import numpy as np

class DecisionEngine:

    def normalize(self,series):
        return (series - series.min()) / (series.max() - series.min() + 1e-9)

    def compute_score(self,df,risk_model):

        df["demand_norm"] = self.normalize(df["predicted_demand"])
        df["profit_norm"] = self.normalize(df["profit"])
        df["velocity_norm"] = self.normalize(df["velocity"])
        df["trend_norm"] = self.normalize(df["trend"])

        df["risk"] = risk_model.predict(df)
        df["risk_norm"] = self.normalize(df["risk"])
        df["score"] = (
            0.35 * df["demand_norm"] +
            0.25 * df["profit_norm"] +
            0.15 * df["velocity_norm"] +
            0.15 * df["trend_norm"] -
            0.10 * df["risk_norm"]
        )

        df = df.sort_values(by="score",ascending=False)

        return df