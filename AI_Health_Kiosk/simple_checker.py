"""
Simple Command-Line Health Checker
This is a basic version you can run without any web interface
"""

import pickle
import pandas as pd

def load_model():
    """Load the trained model"""
    with open('health_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

def get_input(prompt, min_val, max_val, is_float=False):
    """Get valid input from user"""
    while True:
        try:
            if is_float:
                value = float(input(prompt))
            else:
                value = int(input(prompt))
            
            if min_val <= value <= max_val:
                return value
            else:
                print(f"❌ Please enter a value between {min_val} and {max_val}")
        except ValueError:
            print("❌ Please enter a valid number")

def main():
    print("="*50)
    print("🏥 AI SMART HEALTH KIOSK")
    print("="*50)
    print()
    
    # Load the AI model
    print("Loading AI model...")
    model = load_model()
    print("✅ Model loaded successfully!\n")
    
    # Get user inputs
    print("Please enter your health information:\n")
    
    age = get_input("👤 Age (years): ", 1, 120)
    temperature = get_input("🌡️  Temperature (°F): ", 95.0, 106.0, is_float=True)
    heart_rate = get_input("❤️  Heart Rate (beats/min): ", 40, 200)
    spo2 = get_input("🫁 Blood Oxygen SpO2 (%): ", 70, 100)
    num_symptoms = get_input("🤒 Number of symptoms: ", 0, 10)
    
    print("\n" + "="*50)
    print("🤖 AI is analyzing your data...")
    print("="*50 + "\n")
    
    # Create input for the model
    input_data = pd.DataFrame({
        'age': [age],
        'temperature': [temperature],
        'heart_rate': [heart_rate],
        'spo2': [spo2],
        'num_symptoms': [num_symptoms]
    })
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Show results
    print("📊 ASSESSMENT RESULT")
    print("="*50)
    
    if prediction == "LOW":
        print("🟢 RISK LEVEL: LOW")
        print("\n✅ Good news! Your vital signs appear normal.")
        print("\nRecommendations:")
        print("- Continue monitoring your health")
        print("- Maintain a healthy lifestyle")
        print("- Stay hydrated and get enough rest")
    
    elif prediction == "MODERATE":
        print("🟡 RISK LEVEL: MODERATE")
        print("\n⚠️  Attention needed. Some concerning signs detected.")
        print("\nRecommendations:")
        print("- Monitor your symptoms closely")
        print("- Consider consulting a healthcare provider")
        print("- Rest and avoid strenuous activities")
        print("- Drink plenty of fluids")
    
    else:  # HIGH
        print("🔴 RISK LEVEL: HIGH")
        print("\n🚨 IMPORTANT! Multiple concerning indicators detected.")
        print("\nRecommendations:")
        print("- Seek medical attention IMMEDIATELY")
        print("- Do not ignore these symptoms")
        print("- Contact your doctor or visit urgent care")
        print("- Have someone accompany you if possible")
    
    print("="*50)
    print("\n⚠️  This is an AI screening tool, not medical advice.")
    print("💡 Always consult healthcare professionals for medical decisions.\n")
    
    # Ask if user wants to check again
    again = input("Would you like to check another person? (yes/no): ").lower()
    if again == 'yes' or again == 'y':
        print("\n")
        main()
    else:
        print("\n👋 Thank you for using AI Health Kiosk!")

if __name__ == "__main__":
    main()
