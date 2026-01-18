import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

def load_and_clean_data(filepath):
    """
    Loads waste data and cleans it.
    - Transposes data to long format.
    - Handles 'NA' values.
    - Fixes likely unit errors (outliers).
    """
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

    # Melt the dataframe to make it long format: District, Year, Waste
    # Column 0 is District/Year, others are years
    value_vars = df.columns[1:]
    id_vars = [df.columns[0]]
    
    df_long = df.melt(id_vars=id_vars, value_vars=value_vars, var_name='Year', value_name='Waste')
    df_long.rename(columns={df.columns[0]: 'District'}, inplace=True)
    
    # Clean Year column
    df_long['Year'] = pd.to_numeric(df_long['Year'], errors='coerce')
    
    # Clean Waste column
    # Handle 'NA' string and other non-numeric
    df_long['Waste'] = pd.to_numeric(df_long['Waste'], errors='coerce')
    
    # Sort by District and Year
    df_long = df_long.sort_values(by=['District', 'Year'])
    
    # Interpolate missing values per district
    df_long['Waste'] = df_long.groupby('District')['Waste'].transform(lambda x: x.interpolate(method='linear', limit_direction='both'))
    
    # Outlier/Unit Correction Strategy:
    # Some districts (e.g., Gurdaspur) jump from ~100 to ~19000. This looks like a unit change (tons vs kg, or similar).
    # We will detect large jumps (>10x change year-over-year) and assume the larger magnitude is the correct one for 'Total' waste
    # and scale up the smaller numbers, or vice versa. 
    # For municipal waste, values in thousands (metric tonnes) for a district/year is typical.
    # Looking at the data, 19310 is likely correct. 90.96 might be in '000 tonnes? No, 90 tonnes is too small for a year.
    # 90.96 might be TPD (Tons Per Day)? 90 * 365 = 32,850. This matches the magnitude of ~19310 - ~73873 better.
    # Hypothesis: Small numbers are TPD (Tons Per Day), Large numbers are TPY (Tons Per Year).
    # Threshold: If mean of data < 500, assume TPD, multiply by 365? 
    # Let's apply a heuristic correction.
    
    corrected_dfs = []
    for district, group in df_long.groupby('District'):
        group = group.copy()
        # Calculate median of non-zero values
        median_val = group['Waste'].median()
        
        # If median is very small (e.g. < 500), check if there are large values.
        # Actually, let's look at consistency.
        # If a value is < 500 and the median for the district is > 5000, scale it up.
        # Or if the value is suddenly extremely small compared to neighbors.
        
        # Simple heuristic for this specific dataset based on "Gurdaspur" example:
        # 90.96 vs 19310. Ratio is ~212. 
        # TPD * 365 or similar? 
        # Let's standardize to "Annual Waste Generated".
        
        # We will assume values > 2000 are annual tonnes.
        # Values < 500 might be TPD. Multiplier 365.
        
        # Apply TPD -> Annual correction if value < 1000 (Arbitrary threshold based on visual inspection)
        # BUT only if the district ALSO has values > 5000 (indicating a mix of units).
        max_val = group['Waste'].max()
        if max_val > 5000:
            mask = (group['Waste'] < 1000) & (group['Waste'] > 0)
            group.loc[mask, 'Waste'] = group.loc[mask, 'Waste'] * 365
            
        corrected_dfs.append(group)
        
    df_final = pd.concat(corrected_dfs).reset_index(drop=True)
    
    return df_final

def predict_series(years, waste_values, future_years=[2023, 2024]):
    """
    Core prediction logic for a single series of data.
    """
    if len(waste_values) < 2:
        return None
        
    X = np.array(years).reshape(-1, 1)
    y = np.array(waste_values)
    
    # Train Linear Regression Model
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict
    future_X = np.array(future_years).reshape(-1, 1)
    predictions = model.predict(future_X)
    
    # Analyze Trend (Slope)
    slope = model.coef_[0]
    if slope > 100: # Significant increase
        trend = "Increasing"
    elif slope < -100:
        trend = "Decreasing"
    else:
        trend = "Stable"
        
    # Recent Avg for Risk Calculation
    recent_avg = y[-3:].mean() if len(y) >= 3 else y.mean()
    
    # Calculate Growth Rate
    growth_rate = (slope / recent_avg) * 100 if recent_avg != 0 else 0
    
    # Risk Identification
    risk = "Low"
    reason = "Stable or decreasing trend."
    
    if trend == "Increasing":
        if growth_rate > 5:
            risk = "High"
            reason = "Rapidly increasing waste generation (>5% growth)."
        elif growth_rate > 0:
            risk = "Medium"
            reason = "Steady increase in waste."
            
    # Check for Overload (if prediction is significantly higher than historical max)
    hist_max = y.max()
    if predictions[-1] > hist_max * 1.2: # 20% over historical max
        risk = "High"
        reason += " Projected to significantly exceed historical maximums."

    # Explanation text
    explanation = f"The historical data shows a {trend.lower()} trend. "
    if trend == "Increasing":
        explanation += f"Waste generation is growing at approximately {growth_rate:.1f}% per year."
    elif trend == "Decreasing":
        explanation += f"Waste generation is declining."
    else:
        explanation += "Waste generation levels are relatively stable."

    return {
        'slope': slope,
        'trend': trend,
        'risk': risk,
        'reason': reason,
        'predictions': {year: round(val, 2) for year, val in zip(future_years, predictions)},
        'explanation': explanation
    }

def analyze_and_predict(df, future_years=[2023, 2024, 2025]):
    results = []
    
    for district, group in df.groupby('District'):
        # Prepare training data
        train_data = group.dropna(subset=['Waste'])
        
        if len(train_data) < 3:
            results.append({
                'District': district,
                'Status': 'Insufficient Data',
                'Risk': 'Unknown'
            })
            continue
            
        X = train_data['Year'].values
        y = train_data['Waste'].values
        
        res = predict_series(X, y, future_years)
        
        row = {
            'District': district,
            'Trend': res['trend'],
            'Risk': res['risk'],
            'Reason': res['reason'],
            'Historical_Max': round(y.max(), 2)
        }
        
        for year, val in res['predictions'].items():
            if val < 0: val = 0
            row[f'Pred_{year}'] = val
            
        results.append(row)
        
    return pd.DataFrame(results)

def predict_single_district(data_dict, future_years=[2023, 2024]):
    """
    Predicts for a single district based on dictionary input {Year: Waste}.
    Used by Web App.
    """
    years = sorted([int(k) for k in data_dict.keys()])
    values = [float(data_dict[k]) for k in years]
    
    return predict_series(years, values, future_years)

def main():
    input_file = 'MinicipalGenerated.csv'
    output_file = 'District_Waste_Predictions.csv'
    
    print("Loading and cleaning data...")
    df = load_and_clean_data(input_file)
    
    if df is not None:
        print("Data loaded. Performing analysis...")
        results_df = analyze_and_predict(df)
        
        # Display insights to console
        print("\n--- Summary Insights ---")
        high_risk = results_df[results_df['Risk'] == 'High']
        print(f"Total Districts Analyzed: {len(results_df)}")
        print(f"High Risk Districts: {len(high_risk)}")
        if not high_risk.empty:
            print("High Risk Districts:", ", ".join(high_risk['District'].tolist()))
            
        print("\n--- Sample Predictions ---")
        if 'Pred_2023' in results_df.columns:
             print(results_df[['District', 'Trend', 'Risk', 'Pred_2023', 'Pred_2024']].head())
        
        # Save to CSV
        results_df.to_csv(output_file, index=False)
        print(f"\nDetailed report saved to: {output_file}")
        
if __name__ == "__main__":
    main()
