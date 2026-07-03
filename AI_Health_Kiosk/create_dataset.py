"""
Simple Health Dataset Generator
This creates fake but realistic health data for training our ML model
"""

import pandas as pd
import random

def create_simple_health_data():
    """Creates 500 rows of health data"""
    
    data = []
    
    for i in range(500):
        # Generate random age
        age = random.randint(5, 85)
        
        # Decide if person is healthy or sick (70% healthy, 30% sick)
        is_sick = random.random() < 0.3
        
        if is_sick:
            # Sick person - abnormal vitals
            temperature = round(random.uniform(99.5, 103.0), 1)  # High temp
            heart_rate = random.randint(90, 140)  # Fast heart rate
            spo2 = random.randint(85, 94)  # Low oxygen
            num_symptoms = random.randint(2, 5)  # Multiple symptoms
            risk = "HIGH" if temperature > 101 or spo2 < 90 else "MODERATE"
        else:
            # Healthy person - normal vitals
            temperature = round(random.uniform(97.0, 99.0), 1)  # Normal temp
            heart_rate = random.randint(60, 85)  # Normal heart rate
            spo2 = random.randint(95, 100)  # Good oxygen
            num_symptoms = random.randint(0, 1)  # Few/no symptoms
            risk = "LOW"
        
        # Add some variation for older people
        if age > 65:
            heart_rate += random.randint(0, 10)
        
        # Save this person's data
        data.append({
            'age': age,
            'temperature': temperature,
            'heart_rate': heart_rate,
            'spo2': spo2,
            'num_symptoms': num_symptoms,
            'risk': risk
        })
    
    # Convert to DataFrame and save
    df = pd.DataFrame(data)
    df.to_csv('health_data.csv', index=False)
    
    print("✅ Created 500 patient records!")
    print("\nFirst 10 records:")
    print(df.head(10))
    print("\nRisk distribution:")
    print(df['risk'].value_counts())
    
    return df

if __name__ == "__main__":
    create_simple_health_data()
