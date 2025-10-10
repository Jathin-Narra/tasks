import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Data Simulation
# In a realworld type scenario, i would load data from database here.
# For example, we create an artificial dataset.

def create_synthetic_data(num_samples=200):
    """Generates a synthetic dataset for used car price prediction."""

    np.random.seed(42) # for reproducibility

    data = {}
    data['Brand'] = np.random.choice(['Toyota', 'Honda', 'BMW', 'Ford', 'Tesla'], size=num_samples)
    data['Year'] = np.random.randint(2015, 2024, size=num_samples)
    data['Mileage_km'] = np.random.randint(1000, 150000, size=num_samples)
    data['Engine_Size_L'] = np.round(np.random.uniform(1.0, 5.0, size=num_samples), 1)
    data['Fuel_Type'] = np.random.choice(['Gasoline', 'Diesel', 'Electric'], size=num_samples)

    df = pd.DataFrame(data)

    # Calculate base price (simplified logic)
    df['Base_Price'] = 25000 + (df['Engine_Size_L'] * 5000)

    # Adjust price based on Brand (premium brands cost more)
    brand_multipliers = {'Toyota': 1.0, 'Honda': 1.1, 'BMW': 1.8, 'Ford': 0.9, 'Tesla': 2.5}
    df['Price_Multiplier'] = df['Brand'].map(brand_multipliers)

    # Adjust price based on Age (depreciation)
    current_year = 2024
    df['Age'] = current_year - df['Year']
    df['Depreciation'] = df['Age'] * 0.10  # 10% depreciation per year of age
    df['Mileage_Penalty'] = (df['Mileage_km'] / 100000) * 0.20 # Penalty for high mileage

    # Final Price calculation:
    df['Price'] = (df['Base_Price'] * df['Price_Multiplier'] * (1 - df['Depreciation'] - df['Mileage_Penalty'])).round(-2)
    
    # Ensure all prices are positive
    df['Price'] = df['Price'].apply(lambda x: max(5000, x))

    # Drop intermediate columns and the original 'Year' column
    df = df.drop(columns=['Base_Price', 'Price_Multiplier', 'Depreciation', 'Mileage_Penalty', 'Year'])

    print(f"Generated a synthetic dataset with {len(df)} samples.")
    return df

# --- 2. Preprocessing Pipeline Setup ---

def setup_pipeline(df):
    """Defines and sets up the preprocessing and model training pipeline."""
    
    # Define features (X) and target (y)
    X = df.drop('Price', axis=1)
    y = df['Price']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define column types for preprocessing
    numerical_features = ['Mileage_km', 'Engine_Size_L', 'Age']
    categorical_features = ['Brand', 'Fuel_Type']

    # Create the column transformer (preprocessing steps)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features), # Scale numerical features
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features) # One-hot encode categorical features
        ],
        remainder='passthrough' # Keep other columns (none in this case)
    )

    # Create the full pipeline: Preprocessing -> Model
    # We use RandomForestRegressor as the ML model
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10, min_samples_leaf=3))
    ])

    return X_train, X_test, y_train, y_test, model

# --- 3. Model Training and Evaluation ---

def train_and_evaluate(X_train, X_test, y_train, y_test, model):
    """Trains the model and evaluates its performance."""

    print("\n--- Training Model ---")
    model.fit(X_train, y_train)
    print("Model training complete.")

    print("\n--- Model Evaluation (on Test Data) ---")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Absolute Error (MAE): ${mae:,.2f} (Average prediction error)")
    print(f"R-squared (R2) Score: {r2:.4f} (Closer to 1.0 is better)")
    
    return model

# --- 4. Prediction Function ---

def predict_new_car_price(model, new_car_data):
    """
    Predicts the price of a new car based on user input.

    :param model: The trained scikit-learn pipeline model.
    :param new_car_data: A dictionary containing new car features.
    :return: The predicted price (float).
    """

    # Convert the single input dictionary into a DataFrame suitable for the model
    input_df = pd.DataFrame([new_car_data])
    
    # The model handles the preprocessing (scaling, encoding) internally
    predicted_price = model.predict(input_df)[0]
    
    return predicted_price

# --- 5. Main Execution ---

if __name__ == "__main__":
    
    # 1. Prepare Data
    car_data_df = create_synthetic_data(num_samples=500)
    print("\nSample Data Head:")
    print(car_data_df.head())
    
    # 2. Setup Pipeline
    X_train, X_test, y_train, y_test, model_pipeline = setup_pipeline(car_data_df)
    
    # 3. Train and Evaluate
    trained_model = train_and_evaluate(X_train, X_test, y_train, y_test, model_pipeline)

    # 4. Make New Predictions
    print("\n--- Testing New Predictions ---")
    
    # Example 1: A relatively new, low-mileage Honda
    new_car_1 = {
        'Brand': 'Honda',
        'Age': 2, # 2 years old
        'Mileage_km': 15000,
        'Engine_Size_L': 2.0,
        'Fuel_Type': 'Gasoline'
    }
    price_1 = predict_new_car_price(trained_model, new_car_1)
    print(f"\nPredicted price for New Honda (2 yrs, 15k km): ${price_1:,.2f}")
    
    # Example 2: An old, high-mileage BMW (should be lower)
    new_car_2 = {
        'Brand': 'BMW',
        'Age': 8, # 8 years old
        'Mileage_km': 120000,
        'Engine_Size_L': 3.5,
        'Fuel_Type': 'Diesel'
    }
    price_2 = predict_new_car_price(trained_model, new_car_2)
    print(f"Predicted price for Old BMW (8 yrs, 120k km): ${price_2:,.2f}")
    
    # Example 3: A relatively new Tesla (should be higher)
    new_car_3 = {
        'Brand': 'Tesla',
        'Age': 1, # 1 year old
        'Mileage_km': 5000,
        'Engine_Size_L': 0.0, # Electric cars might have 0 engine size
        'Fuel_Type': 'Electric'
    }
    price_3 = predict_new_car_price(trained_model, new_car_3)

    print(f"Predicted price for New Tesla (1 yr, 5k km): ${price_3:,.2f}")
