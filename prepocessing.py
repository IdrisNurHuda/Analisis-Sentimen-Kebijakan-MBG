import re
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Download stopwords jika belum ada
nltk.download('stopwords')

class TextPreprocessor:
    def __init__(self):
        # Inisialisasi Sastrawi & Stopwords
        factory = StemmerFactory()
        self.stemmer = factory.create_stemmer()
        self.stop_words = set(stopwords.words('indonesian'))

    def clean(self, text):
        """Fungsi untuk membersihkan tweet secara menyeluruh"""
        if not text: return ""
        
        # 1. Lowercase
        text = text.lower()
        # 2. Hapus URL, Mention, Hashtag
        text = re.sub(r'http\S+|@\w+|#\w+', '', text)
        # 3. Hapus Karakter Spesial & Angka
        text = re.sub(r'[^a-z\s]', '', text)
        # 4. Tokenisasi & Hapus Stopwords
        tokens = text.split()
        tokens = [w for w in tokens if w not in self.stop_words]
        # 5. Stemming (Mengubah ke kata dasar)
        tokens = [self.stemmer.stem(w) for w in tokens]
        
        return " ".join(tokens)