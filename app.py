from flask import Flask, request, jsonify, render_template
import joblib
import re
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

model = joblib.load('sentiment_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')
print("✅ Model loaded successfully!")

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

SENTIMENT_INFO = {
    'positive': {
        'emoji': '😊',
        'color': '#00e5a0',
        'message': 'This review expresses a POSITIVE sentiment. The user seems satisfied and happy!'
    },
    'negative': {
        'emoji': '😠',
        'color': '#ff4d6d',
        'message': 'This review expresses a NEGATIVE sentiment. The user seems dissatisfied or upset.'
    },
    'neutral': {
        'emoji': '😐',
        'color': '#ffd166',
        'message': 'This review expresses a NEUTRAL sentiment. The opinion is balanced or mixed.'
    }
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        user_text = data.get('text', '').strip()

        if not user_text:
            return jsonify({'error': 'No text provided'}), 400

        if len(user_text.split()) < 2:
            return jsonify({'error': 'Please enter a longer review'}), 400

        cleaned    = preprocess(user_text)
        vectorized = tfidf.transform([cleaned])
        proba      = model.predict_proba(vectorized)[0]
        classes    = list(model.classes_)

        # Build prob dict from actual classes
        prob_dict = {}
        for i, c in enumerate(classes):
            prob_dict[int(c)] = round(float(proba[i]) * 100, 1)

        # Get positive and negative probabilities
        pos_prob = prob_dict.get(2, prob_dict.get(1, 0))
        neg_prob = prob_dict.get(0, 0)

        # Determine sentiment
        if 35 <= pos_prob <= 65:
            sentiment = 'neutral'
        elif pos_prob > 65:
            sentiment = 'positive'
        else:
            if neg_prob < 80:
               sentiment = 'neutral'
            else:
               sentiment = 'negative'

        confidence = round(max(pos_prob, neg_prob), 1)
        info = SENTIMENT_INFO[sentiment]

        all_probs = {
            'positive': pos_prob,
            'negative': neg_prob,
            'neutral':  round(100 - pos_prob - neg_prob if 100 - pos_prob - neg_prob > 0 else abs(pos_prob - neg_prob) / 4, 1),
        }

        return jsonify({
            'sentiment':  sentiment,
            'emoji':      info['emoji'],
            'color':      info['color'],
            'message':    info['message'],
            'confidence': confidence,
            'all_probs':  all_probs,
            'word_count': len(user_text.split()),
        })

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n🚀 Sentiview Chatbot is running!")
    print("🌐 Open your browser: http://localhost:5000\n")
    app.run(debug=False)