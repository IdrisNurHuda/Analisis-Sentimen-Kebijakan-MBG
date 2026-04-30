import os
import joblib
import re
import numpy as np
from flask import Flask, request, render_template
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
import nltk

# Pastikan stopword terunduh
nltk.download('stopwords')

app = Flask(__name__)

# --- CONFIG & LOAD MODEL ---
MODEL_C45_FILE = 'model_c45.pkl'
MODEL_CART_FILE = 'model_cart.pkl'
TFIDF_FILE = 'tfidf_vectorizer.pkl'

factory = StemmerFactory()
stemmer = factory.create_stemmer()
stop_words = set(stopwords.words('indonesian'))

def load_resources():
    try:
        c45 = joblib.load(MODEL_C45_FILE)
        cart = joblib.load(MODEL_CART_FILE)
        tfidf = joblib.load(TFIDF_FILE)
        return c45, cart, tfidf, None
    except Exception as e:
        return None, None, None, str(e)

model_c45, model_cart, tfidf, load_error = load_resources()

# --- PREPROCESSING ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [stemmer.stem(w) for w in tokens]
    return " ".join(tokens)

@app.route('/', methods=['GET', 'POST'])
def index():
    if load_error:
        return f"Error: {load_error}. Pastikan file .pkl ada di folder yang sama."

    prediction_data = None

    if request.method == 'POST':
        raw_text = request.form.get('tweet_text')
        
        if raw_text:
            # 1. Bersihkan Teks
            cleaned = clean_text(raw_text)
            
            # 2. Transformasi ke TF-IDF
            vectorized_text = tfidf.transform([cleaned])
            
            # 3. Prediksi
            res_c45 = model_c45.predict(vectorized_text)[0]
            res_cart = model_cart.predict(vectorized_text)[0]
            
            # Tentukan warna label
            def get_color(label):
                if label == 'positif': return 'bg-green-100 text-green-700 border-green-500'
                if label == 'negatif': return 'bg-red-100 text-red-700 border-red-500'
                return 'bg-gray-100 text-gray-700 border-gray-500'

            prediction_data = {
                'original': raw_text,
                'cleaned': cleaned,
                'c45': res_c45,
                'c45_color': get_color(res_c45),
                'cart': res_cart,
                'cart_color': get_color(res_cart)
            }

    return render_template('index.html', data=prediction_data)

if __name__ == '__main__':
    import nltk
nltk.download('stopwords')
app.run(debug=True)