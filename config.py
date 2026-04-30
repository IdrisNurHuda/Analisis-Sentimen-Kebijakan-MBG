import os

class Config:
    # Path untuk model-model yang sudah ditraining
    MODEL_C45_PATH = 'model_c45.pkl'
    MODEL_CART_PATH = 'model_cart.pkl'
    TFIDF_PATH = 'tfidf_vectorizer.pkl'
    
    # Lokasi Dataset
    DATASET_PATH = 'dataset/DatasetMBG.csv'
    
    # Pengaturan Flask
    DEBUG = True
    SECRET_KEY = os.urandom(24)