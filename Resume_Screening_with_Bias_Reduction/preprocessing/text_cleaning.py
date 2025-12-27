import pandas as pd
import re

# Function to clean resume text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()

# Load cleaned dataset
df = pd.read_csv("data/cleaned_resumes.csv")

# Apply text cleaning
df["resume_text"] = df["resume_text"].apply(clean_text)

# Save updated dataset
df.to_csv("data/cleaned_resumes.csv", index=False)

print("Text cleaned successfully.")
