import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.logger import logging
import numpy as np
import pandas as pd  
from sklearn.model_selection import train_test_split

from src.component.Data_Transformation import DataTransformation
from src.component.Data_Transformation import DataTransformationConfig

from src.component.Model import ModelTrainer
from src.component.Model import ModelTrainerConfig

from src.pipeline.exception import CustomException

from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_data_path: str = str(PROJECT_ROOT / 'artifacts' / 'train.csv')
    test_data_path: str = str(PROJECT_ROOT / 'artifacts' / 'test.csv')
    raw_data_path: str = str(PROJECT_ROOT / 'artifacts' / 'raw.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info('Data Ingestion started')

        try:
            data_path = PROJECT_ROOT / 'src' / 'Notebook' / 'churn_data.csv'
            df = pd.read_csv(data_path)
            logging.info('Read the dataset as DataFrame')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info('Train test split initiated')
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info('Ingestion of the data is completed')

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == '__main__':
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr,test_arr,_ = data_transformation.initiate_data_transformation(train_data, test_data)

    model_trainer = ModelTrainer()
    print(model_trainer.initiate_model_trainer(train_arr, test_arr))
