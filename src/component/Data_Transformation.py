import os
import sys
from src.pipeline.logger import logging
from src.pipeline.exception import CustomException
from src.pipeline.utils import save_object
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from dataclasses import dataclass
import numpy as np
import pandas as pd


class DataTransformationConfig:
    def __init__(self):
        self.preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        try:
            categorical_columns = ['Gender', 'Location', 'Occupation', 'Coverage_Type', 'Payment_Method']
            numerical_columns = ['Income_INR', 'Family_Members', 'Owns_Car', 'Tenure_Months', 'Num_Policies', 'Policy_Premium','Auto_Renewal',
                                 'Add_Ons_Used', 'Claim_Frequency', 'Claim_Rejection_Count', 'Settlement_Time_Days','Support_Interactions',
                                 'Days_Since_Last_Interaction', 'CSAT_Score', 'Premium_Hike_Trend_%'
                                 ,'Age']

            num_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])

            cat_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('one_hot_encoder', OneHotEncoder()),
                ('scaler', StandardScaler(with_mean=False))]
                )

            logging.info(f'Categorical columns: {categorical_columns}')
            logging.info(f'Numerical columns: {numerical_columns}')

            preprocessor = ColumnTransformer([
                ('num_pipeline', num_pipeline, numerical_columns),
                ('cat_pipeline', cat_pipeline, categorical_columns)
            ])

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info('Read train and test data completed')

            logging.info('Obtaining preprocessing object')
            preprocessor_obj = self.get_data_transformer_object()

            target_column_name = 'Churn'
            numerical_columns = ['Income_INR', 'Family_Members', 'Owns_Car', 'Tenure_Months', 'Num_Policies', 'Policy_Premium','Auto_Renewal',
                                 'Add_Ons_Used', 'Claim_Frequency', 'Claim_Rejection_Count', 'Settlement_Time_Days','Support_Interactions',
                                 'Days_Since_Last_Interaction', 'CSAT_Score', 'Premium_Hike_Trend_%'
                                 ,'Age']
            input_feature_train_df = train_df.drop(columns=[target_column_name])
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name])
            target_feature_test_df = test_df[target_column_name]

            logging.info(f'Applying preprocessing object on training dataframe and testing dataframe.')

            input_feature_train_arr = preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info(f'Saved preprocessing object.')
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,obj=preprocessor_obj
            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)