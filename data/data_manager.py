import pandas as pd
import numpy as np

class DataManager:
    def __init__(self,path):
        self.path = path
        self.cach = None
        
    def load_data(self):
        if self.cach is None:
            self.cach = pd.read_csv("data.csv")
        return self.cach
    
    def get_train_data(self):
        df = self.load_data()
        return df[df["day"] <= 40]

    def get_inference_data(self):
        df = self.load()
        return df[df["day"] > 40]

def generate_fallback_data(n=500):
    
    np.random.seed(42)

    customers = [f"C{i}" for i in range(1,21)]
    products = [f"P{i}" for i in range(1,16)]

    data = pd.DataFrame({
        "customers_id": np.random.choice(customers,n),
        "product_id":np.random.choice(products,n),
        "quantity": np.random.randint(1,30,n),
        "day": np.random.randint(1,60,n),

        "price": np.random.randint(5,50,n),
        "cost": np.random.randint(1,30,n),
        "category": np.random.choice(["food","drink","snack"],n)
        })

    return data