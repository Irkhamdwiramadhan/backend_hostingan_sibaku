import pandas as pd
import mysql.connector
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
import pickle
import os
import warnings
import re

# Mengabaikan warning agar log bersih
warnings.filterwarnings('ignore')

# --- Konfigurasi Database ---
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'db_sibaku_tegal'
}
# -----------------------------

MODEL_FILE = 'model.pkl'

def clean_text(text):
    """Membersihkan teks dari karakter non-alfanumerik sederhana."""
    if not isinstance(text, str):
        return ""
    # Hapus karakter selain huruf dan angka, ubah ke huruf kecil
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    # Hapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text

def load_data():
    """Mengambil data KBLI dari database MySQL."""
    print("Mencoba koneksi ke database...")
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        query = "SELECT fitur_ai, kode_kbli FROM kbli_data WHERE fitur_ai IS NOT NULL AND kode_kbli IS NOT NULL AND TRIM(fitur_ai) != ''"
        df = pd.read_sql(query, conn)
        conn.close()
        
        # Bersihkan data teks sebelum masuk model
        df['fitur_ai'] = df['fitur_ai'].apply(clean_text)
        
        print(f"Data berhasil dimuat & dibersihkan. Total {len(df)} baris.")
        return df
    except mysql.connector.Error as err:
        print(f"Gagal koneksi atau query database: {err}")
        return pd.DataFrame()

def train_and_save_model(df):
    """Melatih Model dengan GridSearch untuk mencari setting terbaik otomatis."""
    if df.empty:
        print("Dataset kosong.")
        return False
        
    X = df['fitur_ai']
    y = df['kode_kbli']
    
    # Split data: Test size 15% (kompromi antara 10% dan 20%)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.15,
            random_state=42, 
            stratify=None 
        )
    except Exception as e:
        print(f"Error splitting data: {e}")
        return False
    
    # --- PIPELINE DASAR ---
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True)),
        ('clf', LinearSVC(class_weight='balanced', random_state=42, dual='auto'))
    ])
    
    # --- PARAMETER YANG AKAN DICOBA OTOMATIS (GRID SEARCH) ---
    # Sistem akan mencoba semua kombinasi di bawah ini untuk mencari akurasi tertinggi
    param_grid = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],        # Coba unigram dan bigram
        'tfidf__min_df': [1, 2],                       # Coba minimal muncul 1x atau 2x
        'tfidf__sublinear_tf': [True, False],          # Coba scaling logaritmik atau tidak
        'clf__C': [0.5, 1.0, 5.0, 10.0],               # Coba berbagai kekuatan regularisasi SVM
    }
    
    print(f"Memulai Auto-Tuning (GridSearch) pada {len(X_train)} data latih...")
    print("Proses ini mungkin memakan waktu sedikit lebih lama karena mencoba berbagai kombinasi...")
    
    # GridSearchCV akan menjalankan training berkali-kali (cross-validation)
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1, verbose=1)
    
    try:
        grid_search.fit(X_train, y_train)
        
        # Ambil model terbaik yang ditemukan
        best_model = grid_search.best_estimator_
        
        # Evaluasi model terbaik pada data uji
        accuracy = best_model.score(X_test, y_test)
        
        print(f"\n--- Hasil Tuning Terbaik ---")
        print(f"Parameter Terbaik: {grid_search.best_params_}")
        print(f"Akurasi pada data uji: {accuracy * 100:.2f}%")
        
        # Simpan Model Terbaik
        with open(MODEL_FILE, 'wb') as file:
            pickle.dump(best_model, file)
            
        print(f"Pelatihan Selesai! Model terbaik disimpan ke {MODEL_FILE}")
        return True
        
    except Exception as e:
        print(f"Terjadi kesalahan saat GridSearch: {e}")
        # Fallback manual jika grid search gagal total (misal memori habis)
        print("Mencoba fallback pelatihan manual standar...")
        try:
            pipeline.fit(X_train, y_train)
            accuracy = pipeline.score(X_test, y_test)
            print(f"Akurasi Fallback: {accuracy * 100:.2f}%")
            with open(MODEL_FILE, 'wb') as file:
                pickle.dump(pipeline, file)
            return True
        except:
            return False

if __name__ == '__main__':
    data = load_data()
    if not data.empty:
        train_and_save_model(data)