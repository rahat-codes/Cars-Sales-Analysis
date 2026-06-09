import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class CustomProfileClassifier:
    def fit(self, X_train, y_train):
        """
        TRAINING STEP: Calculate the average specification profile 
        for Passenger Cars (0) and SUVs/Trucks (1) from the training data.
        """
        # Calculate the center (mean vector) for each class
        self.profile_passenger = X_train[y_train == 0].mean(axis=0)
        self.profile_suv       = X_train[y_train == 1].mean(axis=0)
        
    def predict(self, X):
        """
        PREDICTION STEP: Compare a new car against both profiles.
        Classify it based on which profile has the smallest overall difference.
        """
        predictions = []
        for vehicle in X:
            # Measure element-wise divergence variations (L1 Norm / Absolute Error)
            diff_to_passenger = np.sum(np.abs(vehicle - self.profile_passenger))
            diff_to_suv       = np.sum(np.abs(vehicle - self.profile_suv))
            
            # Map closest match boundary
            if diff_to_suv < diff_to_passenger:
                predictions.append(1)  # Classify as Car (SUV/Truck)
            else:
                predictions.append(0)  # Classify as Passenger Car
                
        return np.array(predictions)


# Load the dataset
df = pd.read_csv('Cars_CSV.csv')

# Drop any rows with missing values to ensure safe mathematical matrix math
df = df.dropna(subset=['Engine_size', 'Horsepower', 'Wheelbase', 'Width', 
                       'Length', 'Curb_weight', 'Fuel_capacity', 'Fuel_efficiency', 'Vehicle_type'])

# Extract continuous numerical features into matrix X
feature_cols = ['Engine_size', 'Horsepower', 'Wheelbase', 'Width', 'Length', 'Curb_weight', 'Fuel_capacity', 'Fuel_efficiency']
X = df[feature_cols].values

# Map text labels directly to numbers into 1D target vector y
# 'Passenger' maps to 0, 'Car' (SUVs/Trucks) maps to 1
y = df['Vehicle_type'].map({'Passenger': 0, 'Car': 1}).values

# Split the dataset into 70% Training and 30% Testing
# random_state=42 ensures the data shuffles identically every time for consistency
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# =================================================================
# 3. INITIALIZE, TRAIN, AND ACCURACY EVALUATION
# =================================================================
# Instantiate your custom tool
clf_custom = CustomProfileClassifier()

# Run the training segment to compute class profiles
clf_custom.fit(X_train, y_train)

# Generate predictions on the unseen testing data
predictions_custom = clf_custom.predict(X_test)

# Calculate and print accuracy metrics
accuracy = accuracy_score(y_test, predictions_custom)

print("=== Custom Profile Classifier Evaluation ===")
print(f"Total Test Samples: {len(y_test)}")
print(f"Predictions:        {list(predictions_custom)}")
print(f"Actual Answers:     {list(y_test)}")
print(f"Final Accuracy:     {accuracy * 100:.2f}%")