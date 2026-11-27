import sys
import os
import pandas as pd
from src.pipeline.exception import CustomException
from src.pipeline.logger import logging
from src.pipeline.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
            model_path = os.path.join('artifacts', 'model.pkl')

            preprocessor = load_object(preprocessor_path)
            model = load_object(model_path)

            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            return preds
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:
    def __init__(self,
                    Gender: str,
                    Location: str,
                    Occupation: str,
                    Coverage_Type: str,
                    Payment_Method: str,
                    Income_INR: float,
                    Family_Members: int,
                    Owns_Car: int,
                    Tenure_Months: int,
                    Num_Policies: int,
                    Policy_Premium: float,
                    Auto_Renewal: int,
                    Add_Ons_Used: int,
                    Claim_Frequency: float,
                    Claim_Rejection_Count: int,
                    Settlement_Time_Days: float,
                    Support_Interactions: int,
                    Days_Since_Last_Interaction: float,
                    CSAT_Score: float,
                    Premium_Hike_Trend_Percent: float,
                    Age:int):
            self.Gender = Gender
            self.Location = Location
            self.Occupation = Occupation
            self.Coverage_Type = Coverage_Type
            self.Payment_Method = Payment_Method
            self.Income_INR = Income_INR
            self.Family_Members = Family_Members
            self.Owns_Car = Owns_Car
            self.Tenure_Months = Tenure_Months
            self.Num_Policies = Num_Policies
            self.Policy_Premium = Policy_Premium
            self.Auto_Renewal = Auto_Renewal
            self.Add_Ons_Used = Add_Ons_Used
            self.Claim_Frequency = Claim_Frequency
            self.Claim_Rejection_Count = Claim_Rejection_Count
            self.Settlement_Time_Days = Settlement_Time_Days
            self.Support_Interactions = Support_Interactions
            self.Days_Since_Last_Interaction = Days_Since_Last_Interaction
            self.CSAT_Score = CSAT_Score
            self.Premium_Hike_Trend_Percent = Premium_Hike_Trend_Percent
            self.Age=Age

    def get_data_as_dataframe(self):
        try:
            custom_data_input_dict = {
                'Gender': [self.Gender],
                'Location': [self.Location],
                'Occupation': [self.Occupation],
                'Coverage_Type': [self.Coverage_Type],
                'Payment_Method': [self.Payment_Method],
                'Income_INR': [self.Income_INR],
                'Family_Members': [self.Family_Members],
                'Owns_Car': [self.Owns_Car],
                'Tenure_Months': [self.Tenure_Months],
                'Num_Policies': [self.Num_Policies],
                'Policy_Premium': [self.Policy_Premium],
                'Auto_Renewal': [self.Auto_Renewal],
                'Add_Ons_Used': [self.Add_Ons_Used],
                'Claim_Frequency': [self.Claim_Frequency],
                'Claim_Rejection_Count': [self.Claim_Rejection_Count],
                'Settlement_Time_Days': [self.Settlement_Time_Days],
                'Support_Interactions': [self.Support_Interactions],
                'Days_Since_Last_Interaction': [self.Days_Since_Last_Interaction],
                'CSAT_Score': [self.CSAT_Score],
                'Premium_Hike_Trend_%':[self.Premium_Hike_Trend_Percent],
                'Age':[self.Age]
            }
            df = pd.DataFrame(custom_data_input_dict)
            logging.info('Dataframe Gathered')
            return df
        except Exception as e:
            raise CustomException(e, sys)