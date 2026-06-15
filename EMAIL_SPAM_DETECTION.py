import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
# The standard spam.csv often contains characters that require latin-1 encoding
df = pd.read_csv("spam.csv", encoding="latin-1")

# 2. Data Cleaning
# The dataset usually has extra empty columns (Unnamed: 2, Unnamed: 3, etc.)
# We only need the label ('v1') and the raw text message ('v2')
df = df[['v1', 'v2']]
df.columns = ['Label', 'Text']

# Convert 'ham' (not spam) and 'spam' into binary numerical targets
df['Label'] = df['Label'].map({'ham': 0, 'spam': 1})

# 3. Separate Features and Target
X = df['Text']
y = df['Label']

# 4. Split into Training and Testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Natural Language Processing: Text Vectorization
# We must perform a morphological breakdown of the text into numerical vectors.
# TF-IDF evaluates how important a word is to a specific email relative to the whole dataset.
# 'stop_words=english' automatically removes common uninformative words like "the", "is", "in".
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)

# Fit the vectorizer on the training data and transform it into a matrix
X_train_tfidf = vectorizer.fit_transform(X_train)
# Only transform the test data to prevent data leakage
X_test_tfidf = vectorizer.transform(X_test)

# 6. Initialize and Train the Model
# Multinomial Naive Bayes is an excellent algorithm for discrete NLP features like word counts/frequencies
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 7. Make Predictions
y_pred = model.predict(X_test_tfidf)

# 8. Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
print(f"--- Spam Detection Model Performance ---")
print(f"Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:")
# Target names: 0 is 'Non-Spam (Ham)', 1 is 'Spam'
print(classification_report(y_test, y_pred, target_names=['Non-Spam', 'Spam']))

# 9. Test with custom emails
def predict_spam(email_text):
    # Vectorize the new text
    text_tfidf = vectorizer.transform([email_text])
    # Predict
    prediction = model.predict(text_tfidf)[0]
    return "🚨 SPAM" if prediction == 1 else "✅ SAFE"

# Let's test the model with some custom inputs
print("\n--- Testing Custom Emails ---")
test_email_1 = "Congratulations! You've won a $1000 Walmart gift card. Click here to claim your prize now!"
test_email_2 = "Hey, are we still meeting for lunch tomorrow at 1 PM?"

print(f"Email 1: '{test_email_1}' -> {predict_spam(test_email_1)}")
print(f"Email 2: '{test_email_2}' -> {predict_spam(test_email_2)}")