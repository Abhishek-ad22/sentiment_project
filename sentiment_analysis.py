# sentiment_analysis.py
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ========================
# NLTK setup
# ========================
nltk.download('wordnet')
nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
tokenizer = TreebankWordTokenizer()

# ========================
# Text cleaning
# ========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = tokenizer.tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

# ========================
# Load dataset
# ========================
print("Loading dataset...")
df = pd.read_csv('Reviews.csv')

# Map ratings to sentiment
def map_sentiment(score):
    return 'positive' if score >= 4 else ('negative' if score <= 2 else 'neutral')

df['Sentiment'] = df['Score'].apply(map_sentiment)

# ========================
# Use a sample for faster training
# ========================
print("Using balanced sample for training...")
# Sample ~500 per class
min_count = 500
df_sample = df.groupby('Sentiment').sample(n=min_count, random_state=42)

X = df_sample['Text'].map(clean_text)
y = df_sample['Sentiment']

# ========================
# Vectorization
# ========================
vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X_vec = vectorizer.fit_transform(X)

# ========================
# Train-test split
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

# ========================
# Train model
# ========================
print("Training model...")
model = MultinomialNB()
model.fit(X_train, y_train)

# ========================
# Evaluate
# ========================
print("Evaluating model...")
y_pred = model.predict(X_test)
print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ========================
# Save model + vectorizer
# ========================
joblib.dump(model, 'nb_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("\n✅ Model and vectorizer saved successfully.")
