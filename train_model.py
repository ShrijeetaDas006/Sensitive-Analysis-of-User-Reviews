import nltk
import joblib
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# ── Load real IMDb dataset ────────────────────────────────────────────────────
print("📂 Loading dataset...")
df = pd.read_csv('IMDB Dataset.csv')
print(f"✅ Dataset loaded! Total rows: {len(df)}")

# Keep only positive and negative (IMDb has no neutral)
df.columns = ['review', 'sentiment']
df = df[df['sentiment'].isin(['positive', 'negative'])]

# Use 10000 rows to keep training fast
df = df.sample(10000, random_state=42)
print(f"📊 Using {len(df)} reviews for training")
print(df['sentiment'].value_counts())

# ── Preprocessing ─────────────────────────────────────────────────────────────
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)        # remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)    # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

print("\n⏳ Preprocessing text (this may take 1-2 minutes)...")
df['clean'] = df['review'].apply(preprocess)
print("✅ Preprocessing done!")

# ── Prepare labels ────────────────────────────────────────────────────────────
label_map = {'positive': 2, 'negative': 0}
df['label'] = df['sentiment'].map(label_map)

X_train, X_test, y_train, y_test = train_test_split(
    df['clean'], df['label'], test_size=0.2, random_state=42
)

# ── Train TF-IDF + SVM ────────────────────────────────────────────────────────
print("\n⏳ Training model (this may take 2-3 minutes)...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

model = SVC(kernel='linear', probability=True)
model.fit(X_train_vec, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_vec)
print("\n✅ Model Training Complete!")
print(f"📊 Accuracy: {accuracy_score(y_test, y_pred)*100:.1f}%")
print(classification_report(
    y_test, y_pred,
    target_names=['Negative', 'Positive'],
    zero_division=0
))

# ── Save model ────────────────────────────────────────────────────────────────
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(tfidf,  'tfidf_vectorizer.pkl')
print("💾 Model saved as: sentiment_model.pkl")
print("💾 Vectorizer saved as: tfidf_vectorizer.pkl")
print("\n🚀 Now run: python app.py")