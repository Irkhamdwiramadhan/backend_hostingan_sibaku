from flask import Flask, request, jsonify
import pickle
import os
import subprocess
import json
import numpy as np
import sys
import threading
import datetime
import re

app = Flask(__name__)
MODEL_FILE = 'model.pkl'
STATUS_FILE = 'training_status.json' # File untuk menyimpan status terkini

# --- LOGIKA MODEL ---
model = None

def load_model():
    global model
    if os.path.exists(MODEL_FILE):
        print(f"[SYSTEM] Mengambil model dari {MODEL_FILE}...")
        try:
            with open(MODEL_FILE, 'rb') as file:
                model = pickle.load(file)
            print("[SYSTEM] Model berhasil dimuat.")
        except Exception as e:
            print(f"[SYSTEM] Gagal memuat model: {e}")
            model = None
    else:
        print("[SYSTEM] Model file tidak ditemukan.")
        model = None
    return model

# --- HELPER: SIMPAN STATUS ---
def save_status(status, message, accuracy=None):
    """Menyimpan status pelatihan ke file JSON."""
    data = {
        "status": status, # 'running', 'completed', 'failed'
        "message": message,
        "accuracy": accuracy,
        "last_update": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    try:
        with open(STATUS_FILE, 'w') as f:
            json.dump(data, f)
    except Exception as e:
        print(f"[ERROR] Gagal menyimpan status: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        model = load_model()
        if model is None:
            return jsonify({'error': 'Model belum tersedia.'}), 500

    data = request.get_json(force=True)
    text_input = data.get('text', '')
    
    if not text_input:
        return jsonify({'error': 'Input teks kosong.'}), 400

    try:
        decision_scores = model.decision_function([text_input])[0]
        classes = model.classes_ 
        
        results = []
        for kbli_code, score in zip(classes, decision_scores):
            results.append({'kbli_code': str(kbli_code), 'score': score})
            
        results.sort(key=lambda x: x['score'], reverse=True)
        top_score = results[0]['score'] if results else 0
        
        def interpret_confidence(score):
            if score > 1.0: return 99.99
            if score > 0.5: return float(f"{50 + (score * 40):.2f}")
            if score > 0.0: return float(f"{50 + (score * 10):.2f}")
            return float(f"{5.0 + (score * 5):.2f}") 
        
        top_5_predictions = []
        for pred in results[:5]:
            top_5_predictions.append({
                'kbli_code': pred['kbli_code'],
                'confidence': f"{interpret_confidence(pred['score']):.2f}%"
            })

        if top_score < 0.3: 
            return jsonify({
                'status': 'rejected',
                'message': 'Skor relevansi terlalu rendah.',
                'top_predictions': []
            }), 200 

        return jsonify({
            'status': 'success',
            'query_text': text_input,
            'top_predictions': top_5_predictions
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- ENDPOINT BARU: CEK STATUS ---
@app.route('/training-status', methods=['GET'])
def get_training_status():
    """Mengembalikan status terakhir pelatihan."""
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, 'r') as f:
                return jsonify(json.load(f))
        except:
            return jsonify({"status": "unknown", "message": "Gagal membaca file status."})
    else:
        return jsonify({"status": "idle", "message": "Belum ada pelatihan yang dijalankan."})

# --- WORKER PELATIHAN (LOGIC UTAMA) ---
def run_training_subprocess():
    print("\n>>> [THREAD] MEMULAI PROSES RETRAIN...")
    
    # 1. Update status jadi RUNNING
    save_status("running", "Sedang melatih model... Mohon tunggu.")

    try:
        # Menjalankan script dan MENANGKAP outputnya (capture_output=True)
        result = subprocess.run(
            [sys.executable, 'model_trainer.py'],
            capture_output=True,
            text=True
        )
        
        stdout_log = result.stdout
        stderr_log = result.stderr
        
        # Tampilkan di terminal Flask juga
        print(stdout_log)
        if stderr_log: print(stderr_log)

        if result.returncode == 0:
            # 2a. Jika sukses, cari info akurasi dengan Regex yang LEBIH SPESIFIK
            # Mencari angka di akhir kalimat atau setelah titik dua yang diikuti tanda %
            # Contoh target: "Akurasi: 100.00%" atau "100.00%" di akhir baris
            accuracy = "N/A"
            
            # Regex baru: Mencari angka (int/float) tepat sebelum tanda % 
            # dan memastikan itu bukan bagian dari teks "20% dari dataset"
            # Kita ambil angka terakhir yang ditemukan yang memiliki tanda %
            matches = re.findall(r"(\d{1,3}(?:\.\d+)?)%", stdout_log)
            
            if matches:
                # Ambil nilai terakhir karena biasanya akurasi akhir dicetak paling bawah
                # Atau ambil nilai terbesar jika ada beberapa
                # Dalam log Anda: "20%" muncul duluan, lalu "100.00%" muncul belakangan.
                # Jadi kita ambil matches[-1]
                accuracy = matches[-1] + "%"
            
            save_status("completed", "Pelatihan berhasil selesai.", accuracy)
            print(f">>> [THREAD] STATUS: COMPLETED (Akurasi: {accuracy})")
        else:
            # 2b. Jika gagal
            error_msg = stderr_log if stderr_log else "Unknown error occurred."
            save_status("failed", f"Pelatihan gagal. Code: {result.returncode}. Log: {error_msg[:100]}...") 
            print(">>> [THREAD] STATUS: FAILED")

    except Exception as e:
        save_status("failed", f"System Error: {str(e)}")
        print(f">>> [THREAD] EXCEPTION: {e}")

@app.route('/retrain', methods=['POST'])
def retrain():
    # Jalankan thread
    train_thread = threading.Thread(target=run_training_subprocess)
    train_thread.start()
    
    global model
    model = None 

    return jsonify({
        'status': 'triggered', 
        'message': 'Permintaan diterima. Cek status pembaruan di panel.'
    }), 200

if __name__ == '__main__':
    load_model()
    # Inisialisasi status file jika belum ada
    if not os.path.exists(STATUS_FILE):
        save_status("idle", "Siap untuk pelatihan.")
        
    print("API Flask SIBAKU Tegal berjalan di http://127.0.0.1:5000")
    app.run(debug=True, port=5000, threaded=True)