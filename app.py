# app.py (V4.2: Scaler Fix Edition)
# ==============================================================================
# JANTUNG APLIKASI: MANAJEMEN PREDIKSI & INTELIGENSI BISNIS
# ==============================================================================

import logging
import uuid
import datetime
import warnings

# --- IMPORT KHUSUS UNTUK MENANGANI WARNING SKLEARN ---
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

from flask import Flask, request, jsonify, render_template, Blueprint
import joblib
import pandas as pd
import numpy as np

# ==============================================================================
# 0. KONFIGURASI SISTEM LOGGING
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s [%(module)s]: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ==============================================================================
# 1. KONFIGURASI SENTRAL APLIKASI
# ==============================================================================
class Config:
    """Menyimpan konstanta dan konfigurasi model di satu tempat."""
    
    MODEL_PATH = 'lightgbm_model.pkl'
    SCALER_PATH = 'standard_scaler.pkl'

    # Daftar Fitur Input Mentah yang lengkap (ada di notebook)
    RAW_FEATURES = [
        'Date', 'Store ID', 'Product ID', 'Category', 'Region', 'Inventory Level',
        'Units Sold', 'Units Ordered', 'Price', 'Discount', 'Weather Condition',
        'Promotion', 'Competitor Pricing', 'Seasonality', 'Epidemic',
        'SUPPLIER', 'ITEM TYPE', 'RETAIL SALES', 'holiday_season', 'promotion_applied',
        'competitor_price_index', 'economic_index', 'weather_impact', 'price', 
        'discount_percentage', 'sales_revenue',
        'demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28'
    ]

    NUMERICAL_FEATURES_FOR_CAPPING = [
        'Units Sold', 'Price', 'Inventory Level', 'Units Ordered', 'Competitor Pricing',
        'RETAIL SALES', 'price', 'discount_percentage', 'sales_revenue'
    ]
    
    # DAFTAR FITUR YANG HARUS ADA SEBELUM MASUK KE SCALER
    # Scaler dilatih menggunakan kolom-kolom ini. Urutan tidak masalah, tapi nama harus ada.
    NUMERICAL_FEATURES_TO_SCALE = [
        'Inventory Level', 'Units Sold', 'Units Ordered', 'Price', 'Discount',
        'Promotion', 'Competitor Pricing', 'Epidemic', 'RETAIL SALES',
        'holiday_season', 'promotion_applied', 'competitor_price_index',
        'economic_index', 'weather_impact', 'price', 'discount_percentage',
        'sales_revenue'
    ]

    # Kolom Final yang diharapkan model .predict() (Hasil akhir)
    FINAL_MODEL_FEATURES = [
        'Inventory Level', 'Units Sold', 'Units Ordered', 'Price', 'Discount',
        'Promotion', 'Competitor Pricing', 'Epidemic', 'RETAIL SALES', 'holiday_season',
        'promotion_applied', 'competitor_price_index', 'economic_index', 'weather_impact',
        'price', 'discount_percentage', 'sales_revenue', 'region_Europe', 'region_North America',
        'store_type_Retail', 'store_type_Wholesale', 'category_Cabinets', 'category_Chairs',
        'category_Sofas', 'category_Tables', 'Units Sold_capped', 'Price_capped',
        'Inventory Level_capped', 'Units Ordered_capped', 'Competitor Pricing_capped',
        'RETAIL SALES_capped', 'price_capped', 'discount_percentage_capped', 'sales_revenue_capped',
        'year', 'month', 'day', 'dayofweek', 'dayofyear', 'weekofyear', 'quarter',
        'demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28',
        'Store ID_S001', 'Store ID_S002', 'Store ID_S003', 'Store ID_S004', 'Store ID_S005',
        'Product ID_P0001', 'Product ID_P0002', 'Product ID_P0003', 'Product ID_P0004',
        'Product ID_P0005', 'Product ID_P0006', 'Product ID_P0007', 'Product ID_P0008',
        'Product ID_P0009', 'Product ID_P0010', 'Product ID_P0011', 'Product ID_P0012',
        'Product ID_P0013', 'Product ID_P0014', 'Product ID_P0015', 'Product ID_P0016',
        'Product ID_P0017', 'Product ID_P0018', 'Product ID_P0019', 'Product ID_P0020',
        'Category_Clothing', 'Category_Electronics', 'Category_Furniture', 'Category_Groceries',
        'Category_Toys', 'Region_East', 'Region_North', 'Region_South', 'Region_West',
        'Weather Condition_Cloudy', 'Weather Condition_Rainy', 'Weather Condition_Snowy',
        'Weather Condition_Sunny', 'Seasonality_Autumn', 'Seasonality_Spring',
        'Seasonality_Summer', 'Seasonality_Winter', 'SUPPLIER_Unknown', 'ITEM TYPE_Unknown'
    ]

# ==============================================================================
# 2. INISIALISASI & PEMUATAN ASET
# ==============================================================================
prediction_app = Blueprint('prediction_app', __name__)

model_pipeline = None
scaler = None

try:
    logger.info("⚡ SEDANG MEMUAT MODEL AI & SCALER...")
    model_pipeline = joblib.load(Config.MODEL_PATH)
    scaler = joblib.load(Config.SCALER_PATH)
    logger.info(f"✅ SIAP! Model dan Scaler berhasil diaktifkan.")
except Exception as e:
    logger.critical(f"❌ FATAL ERROR: Gagal memuat aset ML. Pesan Error: {e}")

# ==============================================================================
# 3. FUNGSI PREPROCESSING (CORE ENGINE)
# ==============================================================================
def preprocess_input(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengubah data mentah menjadi format matriks yang 100% cocok dengan training.
    """
    df = input_df.copy()

    # --- LANGKAH 1 (PERBAIKAN UTAMA): BUAT KOLOM HILANG SECARA PAKSA ---
    # Kita harus memastikan semua kolom RAW_FEATURES eksis, bahkan jika tidak ada di JSON input.
    # Jika tidak ada, kita BUAT BARU dan isi dengan nilai default 0 atau 'Unknown'.
    
    for feature in Config.RAW_FEATURES:
        if feature not in df.columns:
            if feature in ['SUPPLIER', 'ITEM TYPE']:
                df[feature] = 'Unknown'
            else:
                # Kolom numerik yang hilang (misal: RETAIL SALES, Units Ordered) diisi 0.0
                df[feature] = 0.0

    # Sekarang 'df' DIJAMIN memiliki kolom seperti 'RETAIL SALES', 'Units Ordered', dll.
    
    # --- Konversi Tipe Data Numerik Aman ---
    numeric_cols = Config.NUMERICAL_FEATURES_TO_SCALE + Config.NUMERICAL_FEATURES_FOR_CAPPING + \
                   ['demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28']
    
    for col in numeric_cols:
        # Kita gunakan 'ignore' untuk kolom yang sudah kita buat sebagai float/int sebelumnya
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Khusus kolom Boolean/Flag
    for col in ['Promotion', 'Epidemic', 'holiday_season', 'promotion_applied', 'weather_impact']:
         df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # --- LANGKAH 2: FEATURE ENGINEERING - WAKTU ---
    try:
        df['Date'] = pd.to_datetime(df['Date'], errors='raise')
        df['year'] = df['Date'].dt.year
        df['month'] = df['Date'].dt.month
        df['day'] = df['Date'].dt.day
        df['dayofweek'] = df['Date'].dt.dayofweek
        df['dayofyear'] = df['Date'].dt.dayofyear
        df['weekofyear'] = df['Date'].dt.isocalendar().week.astype(int)
        df['quarter'] = df['Date'].dt.quarter
    except Exception as e:
        raise ValueError(f"Format Tanggal Salah: {e}")

    # --- LANGKAH 3: SIMULASI CAPPING OUTLIER ---
    for col in Config.NUMERICAL_FEATURES_FOR_CAPPING:
        # Karena kita sudah memastikan kolom ada di Langkah 1, kita bisa langsung copy
        df[f'{col}_capped'] = df[col]

    # --- LANGKAH 4: ONE-HOT ENCODING ---
    ohe_categories = ['Store ID', 'Product ID', 'Category', 'Region', 'Weather Condition', 
                      'Seasonality', 'SUPPLIER', 'ITEM TYPE']
    
    # Pastikan isi kolom kategori aman
    for col in ohe_categories:
        if df[col].isnull().any() or (df[col] == '').any():
             df[col] = df[col].fillna('Unknown').replace('', 'Unknown')

    df = pd.get_dummies(df, columns=ohe_categories, prefix=ohe_categories, dummy_na=False)

    # Hapus kolom tanggal asli
    if 'Date' in df.columns: df = df.drop('Date', axis=1)

    # --- LANGKAH 5: FEATURE SCALING (MASALAH TERATASI) ---
    if scaler:
        # Kita perlu mengurutkan kolom sesuai dengan ekspektasi scaler agar aman
        # Ambil daftar nama fitur yang dikenal oleh scaler (jika tersedia atribut feature_names_in_)
        # Jika tidak, kita gunakan daftar konfigurasi kita yang HARUS sama urutannya saat training
        
        try:
            cols_to_scale = Config.NUMERICAL_FEATURES_TO_SCALE
            # Cek apakah semua kolom numerik untuk scaler sudah tersedia (seharusnya sudah di Langkah 1)
            # Terapkan transformasi
            df[cols_to_scale] = scaler.transform(df[cols_to_scale])
        except Exception as e:
            # Jika ini gagal, berarti urutan kolom scaler vs df tidak cocok, atau nama beda.
            # Ini akan tertangkap di log.
            raise ValueError(f"Gagal melakukan Scaling. Pastikan fitur numerik konsisten. Detail: {e}")

    # --- LANGKAH 6: ALIGNMENT / PENYELARASAN FINAL ---
    # Tambahkan kolom dummy untuk one-hot encoding yang hilang
    for expected_col in Config.FINAL_MODEL_FEATURES:
        if expected_col not in df.columns:
            df[expected_col] = 0
            
    # Ambil HANYA kolom yang diharapkan, dengan urutan yang benar
    df_final = df[Config.FINAL_MODEL_FEATURES]

    return df_final

# ==============================================================================
# 4. FUNGSI ANALISIS BISNIS (THE BRAIN)
# ==============================================================================
def calculate_business_metrics(predicted_units, input_data):
    """
    Menghitung dampak finansial. Revenue = Unit * (Harga - Diskon)
    """
    try:
        price = float(input_data.get('Price', 0) or 0)
        discount_percent = float(input_data.get('Discount', 0) or 0)
        
        discount_amount = price * (discount_percent / 100)
        effective_price = price - discount_amount
        revenue_estimation = predicted_units * effective_price
        
        return {
            'revenue': round(revenue_estimation, 2),
            'price_used': price
        }
    except Exception:
        return {'revenue': 0, 'price_used': 0}

def generate_smart_insight(prediction_val, revenue_val):
    """
    Menghasilkan narasi rekomendasi bisnis yang cerdas.
    """
    # 1. Analisis Volume
    if prediction_val >= 180:
        volume_tag = "<span class='status-badge high'>Sangat Tinggi 🔥</span>"
        stock_advice = "Kondisi ini berisiko <strong>Stockout</strong>. Segera percepat pesanan stok (expedite ordering)."
    elif prediction_val >= 100:
        volume_tag = "<span class='status-badge good'>Sehat & Tinggi 🚀</span>"
        stock_advice = "Pertahankan ketersediaan produk. Momentum penjualan sedang sangat baik."
    elif prediction_val >= 50:
        volume_tag = "<span class='status-badge mid'>Moderat ⚖️</span>"
        stock_advice = "Stok aman. Tidak perlu tindakan khusus, cukup monitoring rutin."
    else:
        volume_tag = "<span class='status-badge low'>Rendah/Lambat 🐌</span>"
        stock_advice = "Risiko <strong>Overstock</strong> (penumpukan barang). Kurangi pesanan stok baru."

    # 2. Analisis Revenue
    revenue_advice = ""
    if revenue_val > 15000:
        revenue_advice = "Produk ini adalah kontributor pendapatan utama (Cash Cow). Prioritaskan *display* di rak depan."
    
    html_output = f"""
    <div class="insight-content">
        <p><strong>Status Permintaan:</strong> {volume_tag}</p>
        <ul class="insight-list">
            <li>{stock_advice}</li>
            {f'<li>{revenue_advice}</li>' if revenue_advice else ''}
        </ul>
        <p class="insight-closing">Strategi: Sesuaikan <em>inventory plan</em> minggu depan.</p>
    </div>
    """
    return html_output

# ==============================================================================
# 5. ENDPOINT & RUTE API
# ==============================================================================
@prediction_app.route('/', methods=['GET'])
def home():
    """Halaman Dashboard UI"""
    return render_template('dashboard.html')

@prediction_app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "active", "models_loaded": (model_pipeline is not None)}), 200

@prediction_app.route('/predict', methods=['POST'])
def predict():
    """
    API PREDIKSI CERDAS
    """
    req_id = str(uuid.uuid4())[:8]
    
    if not model_pipeline or not scaler:
        logger.error(f"❌ [REQ:{req_id}] Prediksi gagal: Model belum siap.")
        return jsonify({'error': 'Layanan AI sedang *booting*. Coba sesaat lagi.'}), 503

    try:
        # A. TERIMA DATA
        input_data = request.get_json()
        if not input_data: return jsonify({'error': 'Payload data kosong.'}), 400
        
        logger.info(f"📨 [REQ:{req_id}] Input Diterima.")

        # B. PREPROCESSING (Engine Room) - Menggunakan list of dict
        if not isinstance(input_data, list): json_payload = [input_data]
        else: json_payload = input_data
        
        input_df_raw = pd.DataFrame(json_payload)
        features_final = preprocess_input(input_df_raw)
        
        # C. PREDIKSI (Core AI)
        raw_pred = model_pipeline.predict(features_final)[0]
        volume_pred = int(max(0, round(raw_pred)))

        # D. ANALISIS BISNIS
        fin_metrics = calculate_business_metrics(volume_pred, input_data)
        insight_html = generate_smart_insight(volume_pred, fin_metrics['revenue'])

        logger.info(f"💡 [REQ:{req_id}] Hasil: {volume_pred:.2f} Unit | Rev: ${fin_metrics['revenue']}")

        # E. RETURN JSON
        return jsonify({
            'success': True,
            'prediction': {
                'value': volume_pred,
                'unit': 'Units'
            },
            'business_impact': {
                'revenue_estimation': fin_metrics['revenue'],
                'currency': 'USD'
            },
            'analysis': {
                'insight_html': insight_html
            }
        }), 200

    except ValueError as ve:
        logger.error(f"⚠️ [REQ:{req_id}] Validasi Error: {ve}")
        # Kembalikan pesan error yang manusiawi (tanpa stacktrace teknis yang membingungkan)
        return jsonify({'error': f'Format data tidak valid: {str(ve)}'}), 400
    except Exception as e:
        logger.critical(f"🔥 [REQ:{req_id}] ERROR FATAL: {e}", exc_info=True)
        # Menangkap error detail dari sistem scaler
        return jsonify({'error': f'Kesalahan Sistem: {str(e)}'}), 500

# ==============================================================================
# 6. APPLICATION FACTORY
# ==============================================================================
def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    app.register_blueprint(prediction_app)
    return app