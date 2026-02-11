import pandas as pd
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import datetime

print("Starting training pipeline...")

# Load dataset
df = pd.read_csv("mail_data.csv", encoding='latin-1')
print("Columns found in dataset:", df.columns)

# Map your dataset columns to standard names
df = df[['Category','Message']]
df.columns = ['label','text']

# Convert labels to numbers
df['label'] = df['label'].map({'ham':0, 'spam':1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# Preprocessing + model
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

preds = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds)

metrics = {
    "accuracy": accuracy,
    "f1_score": f1,
    "timestamp": str(datetime.datetime.now())
}

print("New Model Metrics:", metrics)

# Save artifacts
joblib.dump(model, "new_model.joblib")
joblib.dump(vectorizer, "new_vectorizer.joblib")

with open("new_metrics.json","w") as f:
    json.dump(metrics,f,indent=4)

print("Training completed successfully!")
