import pandas as pd
import re

# Function to remove sensitive attributes
def remove_sensitive_info(text):
    text = re.sub(r'\b(Male|Female|male|female)\b', '', text)
    text = re.sub(r'\b\d{2}\b', '', text)
    text = re.sub(r'\b(IIT|NIT|MIT|Harvard)\b', '', text)
    return text.strip()

# Load raw dataset
df = pd.read_csv("data/raw_resumes.csv")

# Apply bias removal
df["resume_text"] = df["resume_text"].apply(remove_sensitive_info)

# Save cleaned dataset
df.to_csv("data/cleaned_resumes.csv", index=False)

print("Bias removed successfully. Cleaned dataset created.")
