from retail.pipeline.train_pipelines import TrainPipeline
from data.data_manager import DataManager
from engine.scorer import DecisionEngine

def main():

    try:
        data = DataManager()
        
        pipeline = TrainPipeline(data_source=data.get_train_data)

        pipeline.run()

    except Exception as e:
        print(f"System crashed: {e}")

    finally:
        print("pipeline finished")