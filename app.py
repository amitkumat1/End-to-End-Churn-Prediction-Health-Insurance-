from flask import Flask, request, render_template
import pandas as pd
from src.pipeline1.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__, template_folder='template')

app = application

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('form.html')
    else:
        data = CustomData(
            Gender=request.form.get('Gender'),
            Location=request.form.get('Location'),
            Occupation=request.form.get('Occupation'),
            Coverage_Type=request.form.get('Coverage_Type'),
            Payment_Method=request.form.get('Payment_Method'),
            Income_INR=float(request.form.get('Income_INR')),
            Family_Members=int(request.form.get('Family_Members')),
            Owns_Car=int(request.form.get('Owns_Car')),
            Tenure_Months=int(request.form.get('Tenure_Months')),
            Num_Policies=int(request.form.get('Num_Policies')),
            Policy_Premium=float(request.form.get('Policy_Premium')),
            Auto_Renewal=int(request.form.get('Auto_Renewal')),
            Add_Ons_Used=int(request.form.get('Add_Ons_Used')),
            Claim_Frequency=float(request.form.get('Claim_Frequency')),
            Claim_Rejection_Count=int(request.form.get('Claim_Rejection_Count')),
            Settlement_Time_Days=float(request.form.get('Settlement_Time_Days')),
            Support_Interactions=int(request.form.get('Support_Interactions')),
            Days_Since_Last_Interaction=float(request.form.get('Days_Since_Last_Interaction')),
            CSAT_Score=float(request.form.get('CSAT_Score')),
            Premium_Hike_Trend_Percent=float(request.form.get('Premium_Hike_Trend_Percent')),
            Age=int(request.form.get('Age'))
        )

        pred_df = data.get_data_as_dataframe()
        print(pred_df)
        print("Before Prediction")
        predict_pipeline = PredictPipeline()
        print("Mid Prediction")
        results = predict_pipeline.predict(pred_df)
        print("After Prediction")
        return render_template('form.html', results=results[0])



if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True)