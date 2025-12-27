import pandas as pd

# Load dataset
df = pd.read_csv("data/cleaned_resumes.csv")

# Function to measure demographic parity
def demographic_parity(df):
    male_rate = df[df["gender"] == "Male"]["selected"].mean()
    female_rate = df[df["gender"] == "Female"]["selected"].mean()
    return abs(male_rate - female_rate)

# Print bias gap
print("Demographic Parity Bias Gap:", demographic_parity(df))
