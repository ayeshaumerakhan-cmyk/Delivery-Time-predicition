
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("delivery_time_model.pkl")

# New order details
new_data = pd.DataFrame({
    "distance_km": [10],
    "items": [3],
    "traffic_level": ["5"],
    "preparation_minutes": [30]
})

# Create the same features used during training
new_data["total_preparation_distance"] = (
    new_data["preparation_minutes"] * new_data["distance_km"]
)

new_data["distance_per_item"] = (
    new_data["distance_km"] / new_data["items"]
)

# Make prediction
prediction = model.predict(new_data)

print("Predicted Delivery Time:", round(prediction[0], 2), "minutes")