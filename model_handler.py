import joblib
from config import Config

class SentimentModel:
    def __init__(self):
        self.c45 = None
        self.cart = None
        self.tfidf = None
        self.is_loaded = False
        self.error_msg = None

    def load(self):
        """Memuat file .pkl ke aplikasi"""
        try:
            self.c45 = joblib.load(Config.MODEL_C45_PATH)
            self.cart = joblib.load(Config.MODEL_CART_PATH)
            self.tfidf = joblib.load(Config.TFIDF_PATH)
            self.is_loaded = True
            return True
        except Exception as e:
            self.error_msg = str(e)
            return False

    def predict_all(self, processed_text):
        """Melakukan prediksi menggunakan kedua algoritma"""
        if not self.is_loaded:
            return None
        
        # Transform teks ke vektor TF-IDF
        vec = self.tfidf.transform([processed_text])
        
        # Prediksi
        res_c45 = self.c45.predict(vec)[0]
        res_cart = self.cart.predict(vec)[0]
        
        return {
            'c45': res_c45,
            'cart': res_cart
        }