import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("Resume.csv")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data["Resume_str"], data["Category"], test_size=0.2, random_state=42
)

# Create NLP Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1,2))),
    ("clf", MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Save model
with open("resume_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully and saved!")
