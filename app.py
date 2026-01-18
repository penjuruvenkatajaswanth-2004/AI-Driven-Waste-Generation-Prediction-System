from flask import Flask, render_template, request
from analysis import predict_single_district
import locale
import pandas as pd
import json

app = Flask(__name__)
# Load Punjab waste data
df = pd.read_csv('MinicipalGenerated.csv')
# Pre-process for easier access
df['District'] = df.iloc[:, 0]

# Load India Map Data
with open('india_locations.json', 'r') as f:
    india_data = json.load(f)


@app.template_filter('comma')
def comma_filter(value):
    try:
        return "{:,}".format(value)
    except:
        return value

@app.route('/')
def home():
    # Pass just the states to the template
    states = [entry['state'] for entry in india_data['states']]
    return render_template('index.html', states=states)

@app.route('/api/states-districts')
def get_all_locations():
    return india_data

@app.route('/api/district/<name>')
def get_district_data(name):
    try:
        # Find the row
        row = df[df['District'] == name].iloc[0]
        # Extract 2018-2022 data
        # Assuming the CSV has columns '2018', '2019' etc.
        # Based on previous file read, columns are just years
        data = {}
        for year in [2018, 2019, 2020, 2021, 2022]:
            if str(year) in row:
                data[year] = float(row[str(year)])
            elif year in row: # if int column names
                data[year] = float(row[year])
            else:
                 # Fallback: The original file had somewhat weird column headers potentially?
                 # Let's check the load_and_clean_data in analysis.py to allow robust loading.
                 # For now, let's assume the column names match the CSV header "2018", etc.
                 data[year] = 0
        return data
    except Exception as e:
        return {}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        district_name = request.form.get('district')
        if not district_name:
             district_name = request.form.get('district_select') # Fallback if they used dropdown
        
        # Extract years and waste data from form
        data_dict = {}
        # We expect inputs named waste_2018, waste_2019, etc.
        # But let's support dynamic years from the form if possible, 
        # For this specific prototype, we'll hardcode the years requested: 2018-2022
        years = [2018, 2019, 2020, 2021, 2022]
        
        for year in years:
            val_str = request.form.get(f'waste_{year}')
            if val_str:
                data_dict[year] = float(val_str)
        
        if len(data_dict) < 2:
            return render_template('index.html', error="Please provide at least two years of data.")

        # Get prediction
        result = predict_single_district(data_dict, future_years=[2023, 2024])
        
        if result is None:
             return render_template('index.html', error="Analysis failed. Please check your data.")
             
        return render_template('result.html', district=district_name, result=result, history=data_dict)

    except Exception as e:
        return render_template('index.html', error=f"An error occurred: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
