import os
import io
import sys
import pandas as pd
import numpy as np
import requests
import threading
import time                    # ADD THIS LINE
from watchdog.observers import Observer    # ADD THIS LINE
from watchdog.events import FileSystemEventHandler    # ADD THIS LINE
import joblib
import joblib
import logging
from datetime import datetime, timedelta, date
from typing import List, Optional, Dict, Any, Tuple
from geopy.geocoders import Nominatim  # For city → lat/lon conversion
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool
from alert_system import check_and_alert

# Load environment variables
load_dotenv()

# SQLAlchemy Base
Base = declarative_base()

# Database Table Definition
class Prediction(Base):
    """Predictions table - stores all sales predictions"""
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(20), nullable=False, index=True)
    store_id = Column(String(50), nullable=False, index=True)
    sku = Column(String(50), nullable=False, index=True)
    predicted_units = Column(Float, nullable=False)
    temperature = Column(Float)
    promotion = Column(String(100))
    discount = Column(Float, default=0.0)
    revenue = Column(Float)
    store_type = Column(String(50))
    city = Column(String(100))
    category = Column(String(100))
    last_updated = Column(DateTime, default=datetime.now)
    
    __table_args__ = (
        Index('idx_unique_prediction', 'date', 'store_id', 'sku', unique=True),
    )
    
    def to_dict(self):
        """Convert record to dictionary"""
        return {
            'date': self.date,
            'store_id': self.store_id,
            'sku': self.sku,
            'predicted_units': self.predicted_units,
            'temperature': self.temperature,
            'promotion': self.promotion,
            'discount': self.discount,
            'revenue': self.revenue,
            'store_type': self.store_type,
            'city': self.city,
            'category': self.category,
            'last_updated': self.last_updated
        }

# Database Service Class
class DatabaseService:
    """MySQL Database Service for Sales Forecasting"""
    
    def __init__(self):
        """Initialize database connection"""
        # Build MySQL connection URL
        self.database_url = (
            f"mysql+pymysql://{DB_CONFIG['DB_USER']}:{DB_CONFIG['DB_PASSWORD']}"
            f"@{DB_CONFIG['DB_HOST']}:{DB_CONFIG['DB_PORT']}/{DB_CONFIG['DB_NAME']}"
        )
        
        # Create engine with connection pooling
        self.engine = create_engine(
            self.database_url,
            poolclass=QueuePool,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True
        )
        
        # Create session factory
        self.SessionLocal = sessionmaker(bind=self.engine)
        
        # Create tables if not exist
        Base.metadata.create_all(self.engine)
        print("✅ Connected to MySQL database")
    
    def get_session(self):
        """Get a new database session"""
        return self.SessionLocal()
    
    def save_predictions_batch(self, records):
        """Save multiple predictions (INSERT or UPDATE)"""
        if not records:
            return True
        
        session = self.get_session()
        try:
            for r in records:
                # Check if exists
                existing = session.query(Prediction).filter(
                    Prediction.date == r['date'],
                    Prediction.store_id == r['store_id'],
                    Prediction.sku == r['sku']
                ).first()
                
                if existing:
                    # Update existing
                    existing.predicted_units = r['predicted_units']
                    existing.temperature = r.get('temperature')
                    existing.promotion = r.get('promotion')
                    existing.discount = r.get('discount', 0.0)
                    existing.revenue = r.get('revenue')
                    existing.store_type = r.get('store_type')
                    existing.city = r.get('city')
                    existing.category = r.get('category')
                    existing.last_updated = datetime.now()
                else:
                    # Insert new
                    pred = Prediction(
                        date=r['date'],
                        store_id=r['store_id'],
                        sku=r['sku'],
                        predicted_units=r['predicted_units'],
                        temperature=r.get('temperature'),
                        promotion=r.get('promotion'),
                        discount=r.get('discount', 0.0),
                        revenue=r.get('revenue'),
                        store_type=r.get('store_type'),
                        city=r.get('city'),
                        category=r.get('category'),
                        last_updated=datetime.now()
                    )
                    session.add(pred)
            
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            print(f"❌ Database error: {e}")
            return False
        finally:
            session.close()
    
    def get_recent_sales(self, store_id, sku, days_back):
        """Get recent sales for lag features"""
        session = self.get_session()
        try:
            target_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
            result = session.query(Prediction.predicted_units).filter(
                Prediction.date == target_date,
                Prediction.store_id == store_id,
                Prediction.sku == sku
            ).first()
            return float(result[0]) if result else 50.0
        except:
            return 50.0
        finally:
            session.close()
    
    def get_rolling_average(self, store_id, sku, window_days):
        """Get rolling average for lag features"""
        from sqlalchemy import func
        session = self.get_session()
        try:
            end_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            start_date = (datetime.now() - timedelta(days=window_days+1)).strftime("%Y-%m-%d")
            result = session.query(func.avg(Prediction.predicted_units)).filter(
                Prediction.date.between(start_date, end_date),
                Prediction.store_id == store_id,
                Prediction.sku == sku
            ).scalar()
            return float(result) if result else 50.0
        except:
            return 50.0
        finally:
            session.close()
    
    def get_stored_temperature(self, date_obj, store_id):
        """Get temperature from existing prediction"""
        session = self.get_session()
        try:
            result = session.query(Prediction.temperature).filter(
                Prediction.date == date_obj.strftime("%Y-%m-%d"),
                Prediction.store_id == store_id
            ).first()
            return result[0] if result else None
        except:
            return None
        finally:
            session.close()
    
    def export_to_dataframe(self):
        """Export all predictions to DataFrame"""
        session = self.get_session()
        try:
            results = session.query(Prediction).order_by(
                Prediction.date, Prediction.store_id, Prediction.sku
            ).all()
            return pd.DataFrame([r.to_dict() for r in results])
        finally:
            session.close()        



# Build tag to confirm the correct file is running
print("Loaded pred2.py build: FINAL-FIX-ILOC-2025-08-15-16:38")

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ===== CONFIG =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG = {
    "MODEL_FILE": os.path.join(BASE_DIR, "model_pipeline.pkl"),
    "METRICS_FILE": os.path.join(BASE_DIR, "model_metrics.pkl"),
    "STORES_FILE": os.path.join(BASE_DIR, "7eleven_stores_data.csv"),
    "SKUS_FILE": os.path.join(BASE_DIR, "7eleven_skus_data.csv"),
    "EXPORT_DIR": BASE_DIR,
    "EXPORT_FILENAME": "predictions_latest.csv",
    "EXPORT_SNAPSHOTS": True,
    "AUTOMATION_INTERVAL_SEC": 1800,
    "TEMP_THRESHOLD": 3.0,
    "BATCH_SIZE": 5000,
    "API_TIMEOUT_SEC": 10,
    # Weather settings
    "WEATHER_PROVIDER": "open_meteo",
    "WEATHER_SECONDARY_PROVIDER": "weatherapi",
    "FAIL_WITHOUT_REAL_WEATHER": True,
    # Promotion settings
    "PROMO_FILE": os.path.join(BASE_DIR, "real_promotions.csv"),
    "PROMO_SECONDARY_FILE": os.path.join(BASE_DIR, "backup_promotions.csv"),
    "FAIL_WITHOUT_PROMO": False,
    "DEFAULT_COUNTRY": "US",
    # Added flags
    "AUTOMATION_ENABLED": True,      # prevent auto “today” runs unless enabled
    "PROMO_LOG_LEVEL": "DEBUG",        # reduce promo missing noise to INFO/DEBUG
    "GEOCODE_TIMEOUT_SEC": 8,         # geocode timeout
    "GEOCODE_RETRIES": 2,             # geocode retries
    "DAILY_AUTO_RUN": True,
    "TEMP_CHANGE_THRESHOLD": 3.0,
    "AUTO_RUN_HOUR": 6,
    "PREDICTION_DAYS_AHEAD": 7,
    "WEATHER_CHECK_INTERVAL": 3600,
    "PROMO_CHECK_INTERVAL": 900,
}
# Database Configuration (from environment variables)
DB_CONFIG = {
    "DB_HOST": os.getenv("DB_HOST", "localhost"),
    "DB_PORT": os.getenv("DB_PORT", "3306"),
    "DB_NAME": os.getenv("DB_NAME", "sales_forecast"),
    "DB_USER": os.getenv("DB_USER", "forecast_user"),
    "DB_PASSWORD": os.getenv("DB_PASSWORD", ""),
}

# Setup logging to FILE ONLY (no console for background tasks)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('logs/system.log', encoding='utf-8')  # File only!
    ]
)
os.makedirs('logs', exist_ok=True)

# Create a separate logger for background tasks (FILE ONLY)
background_logger = logging.getLogger('background')
background_logger.setLevel(logging.INFO)
background_logger.propagate = False  # Don't show in console!

# Add file handler with UTF-8 encoding
bg_handler = logging.FileHandler('logs/background.log', encoding='utf-8')  # ADD encoding='utf-8'!
bg_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
background_logger.addHandler(bg_handler)

# ============================================================================
# ERROR HANDLING FUNCTIONS
# ============================================================================

def load_model_safely(model_name=None, model_type=None):
    """Load model with error handling - supports sklearn AND LSTM"""
    import os
    import joblib
    
    print("🔧 Loading prediction model...")
    
    # Auto-detect if not provided
    if model_name is None or model_type is None:
        model_name, model_type = detect_best_model()
    
    # Build path based on model type
    if model_type == 'lstm':
        model_path = f'models/saved_models/best_model_{model_name}.h5'
    else:
        model_path = f'models/saved_models/best_model_{model_name}.pkl'
    
    print(f"   Loading: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model file not found: {model_path}")
        print(f"💡 Run 'python fortest.py' first to train the model")
        return None, None
    
    try:
        if model_type == 'lstm':
            # Load LSTM model
            print("   📦 Loading LSTM model...")
            from tensorflow import keras
            model = keras.models.load_model(model_path)
            
            # Load scalers
            print("   📦 Loading LSTM scalers...")
            scaler_path = 'models/saved_models/lstm_scaler.pkl'
            feature_scaler_path = 'models/saved_models/lstm_feature_scaler.pkl'
            
            scalers = {}
            if os.path.exists(scaler_path):
                scalers['target_scaler'] = joblib.load(scaler_path)
                print("      ✅ Target scaler loaded")
            else:
                print("      ⚠️  Target scaler not found")
                
            if os.path.exists(feature_scaler_path):
                scalers['feature_scaler'] = joblib.load(feature_scaler_path)
                print("      ✅ Feature scaler loaded")
            else:
                print("      ⚠️  Feature scaler not found")
            
            # Load metadata
            metadata_path = 'models/saved_models/lstm_metadata.pkl'
            if os.path.exists(metadata_path):
                metadata = joblib.load(metadata_path)
                scalers['sequence_length'] = metadata.get('sequence_length', 30)
                scalers['numeric_features'] = metadata.get('numeric_features', [])
                print(f"      ✅ Metadata loaded (sequence_length: {scalers['sequence_length']})")
            else:
                scalers['sequence_length'] = 30
                scalers['numeric_features'] = []
                print("      ⚠️  Metadata not found, using defaults")
            
            print(f"   ✅ LSTM model loaded successfully")
            print(f"      Sequence length: {scalers['sequence_length']}")
            print(f"      Features: {len(scalers['numeric_features'])}")
            
            return model, scalers
            
        else:
            # Load sklearn model (pipeline)
            print(f"   📦 Loading {model_name} model...")
            model = joblib.load(model_path)
            print(f"   ✅ {model_name} model loaded successfully")
            return model, None
            
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def load_feature_names_safely(feature_path='models/saved_models/feature_names.txt'):
    """Load feature names with error handling"""
    import os
    
    if not os.path.exists(feature_path):
        print(f"⚠️  Feature names file not found: {feature_path}")
        return None
    
    try:
        with open(feature_path, 'r') as f:
            feature_names = [line.strip() for line in f.readlines()]
        print(f"✅ Loaded {len(feature_names)} features")
        return feature_names
    except Exception as e:
        print(f"❌ ERROR loading features: {e}")
        return None
       

def detect_best_model():
    """Detect which model was selected as best during training"""
    import os
    import json
    
    print("🔍 Detecting best model...")
    
    # Method 1: Check for metadata file (most reliable)
    metadata_path = 'models/saved_models/best_model_metadata.json'
    
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            model_name = metadata.get('model_name', 'XGBoost')
            model_type = metadata.get('model_type', 'sklearn')
            print(f"   ✅ Found metadata: {model_name} ({model_type})")
            return model_name, model_type
        except Exception as e:
            print(f"   ⚠️  Could not read metadata: {e}")
    
    # Method 2: Check which model files exist (fallback)
    print("   🔍 Checking for model files...")
    model_dir = 'models/saved_models'
    
    if os.path.exists(f'{model_dir}/best_model_LSTM.h5'):
        print("   ✅ Found LSTM model")
        return 'LSTM', 'lstm'
    elif os.path.exists(f'{model_dir}/best_model_GradientBoosting.pkl'):
        print("   ✅ Found GradientBoosting model")
        return 'GradientBoosting', 'sklearn'
    elif os.path.exists(f'{model_dir}/best_model_RandomForest.pkl'):
        print("   ✅ Found RandomForest model")
        return 'RandomForest', 'sklearn'
    elif os.path.exists(f'{model_dir}/best_model_XGBoost.pkl'):
        print("   ✅ Found XGBoost model")
        return 'XGBoost', 'sklearn'
    elif os.path.exists(f'{model_dir}/best_model_Ridge.pkl'):
        print("   ✅ Found Ridge model")
        return 'Ridge', 'sklearn'
    else:
        print("   ⚠️  No best model found, defaulting to XGBoost")
        return 'XGBoost', 'sklearn'       
        
        
# ============================================================================
# INPUT VALIDATION CLASS
# ============================================================================

class InputValidator:
    """Validates prediction inputs"""
    
    def validate_store_id(self, store_id):
        """Validate store ID"""
        if not store_id or store_id == "":
            raise ValueError("Store ID cannot be empty")
        return True
    
    def validate_sku(self, sku):
        """Validate SKU"""
        if not sku or sku == "":
            raise ValueError("SKU cannot be empty")
        return True
    
    def validate_date(self, date):
        """Validate date format"""
        import pandas as pd
        try:
            pd.to_datetime(date)
            return True
        except:
            raise ValueError(f"Invalid date format: {date}. Use YYYY-MM-DD")
    
    def validate_temperature(self, temp):
        """Validate temperature"""
        try:
            temp = float(temp)
            if not (-50 <= temp <= 150):
                raise ValueError(f"Temperature {temp} out of valid range (-50 to 150)")
            return True
        except ValueError as e:
            raise ValueError(f"Invalid temperature: {e}")
    
    def validate_all(self, store_id, sku, date, temperature):
        """Validate all inputs at once"""
        print("🔍 Validating inputs...")
        
        try:
            self.validate_store_id(store_id)
            self.validate_sku(sku)
            self.validate_date(date)
            self.validate_temperature(temperature)
            
            print("✅ All inputs valid")
            return True
            
        except ValueError as e:
            print(f"❌ Validation Error: {e}")
            return False
            

# ============================================================================
# SALES PREDICTOR CLASS
# ============================================================================

class SalesPredictor:
    """Production-ready sales prediction system"""
    
    def __init__(self, feature_path='models/saved_models/feature_names.txt'):
        """Initialize predictor with automatic model detection"""
        
        print("\n" + "="*80)
        print("🚀 INITIALIZING SALES PREDICTION SYSTEM")
        print("="*80 + "\n")
        
        # Auto-detect and load best model
        print("🔍 Auto-detecting best model...")
        self.model_name, self.model_type = detect_best_model()
        self.model, self.model_metadata = load_model_safely(self.model_name, self.model_type)
        
        if self.model is None:
            raise Exception("Failed to load model")
        
        print(f"\n   ✅ Model loaded successfully!")
        print(f"      Model name: {self.model_name}")
        print(f"      Model type: {self.model_type}")
        
        # Store model info for prediction logic
        self.is_lstm = (self.model_type == 'lstm')
        
        if self.is_lstm:
            print(f"      LSTM sequence length: {self.model_metadata.get('sequence_length', 30)}")
            print(f"      LSTM features: {len(self.model_metadata.get('numeric_features', []))}")
        
        # Load feature names
        self.feature_names = load_feature_names_safely(feature_path)
        if self.feature_names is None:
            print("⚠️  Continuing without feature names")
        
        # Initialize validator
        self.validator = InputValidator()
        
        print("\n✅ Prediction system ready!\n")
    
    def prepare_features(self, store_id, sku, date, temperature, **kwargs):
        """Prepare features for prediction"""
        import pandas as pd
        
        print("⚙️  Preparing features...")
        
        # Create base dataframe
        data = {
            'store_id': [store_id],
            'sku': [sku],
            'date': [pd.to_datetime(date)],
            'temperature': [temperature]
        }
        
        # Add any additional features passed
        data.update(kwargs)
        
        df = pd.DataFrame(data)
        
        # Add date features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)
        df['quarter'] = df['date'].dt.quarter
        
        print(f"✅ Prepared {len(df.columns)} features")
        
        return df
    
    def predict(self, store_id, sku, date, temperature, **kwargs):
        """Main prediction - routes to sklearn or LSTM"""
        
        if self.is_lstm:
            prediction = self._predict_lstm(...)
        else:
            prediction = self._predict_sklearn(...)
        
        return result
    
    def _predict_sklearn(self, store_id, sku, date, temperature, **kwargs):
        """For regular models - 1 row prediction"""
        df = self.prepare_features(...)
        prediction = self.model.predict(df)
        return prediction
    
    def _predict_lstm(self, store_id, sku, date, temperature, **kwargs):
        """For LSTM - 30-day sequence prediction"""
        # Load historical data
        # Get last 30 days
        # Scale features
        # Create sequence (1, 30, 41)
        # Predict
        # Inverse scale
        return prediction

            
# ===== HELPER FUNCTIONS (ORGANIZED ORDER - CHANGE #4) =====

# CHANGE #1: Holiday Detection (Industry Standard)
def get_holiday_indicator(date_obj: datetime) -> int:
    """Industry standard holiday detection using holidays library."""
    try:
        import holidays
        us_holidays = holidays.UnitedStates(years=date_obj.year)
        return 1 if date_obj.date() in us_holidays else 0
    except ImportError:
        logging.warning("holidays library not installed. Install with: pip install holidays")
        return 0  # No hardcoded fallback - just return 0

# CHANGE #2: Dynamic Weather-Sensitive Product Detection
def analyze_weather_sensitivity_from_actual_data(skus_df: pd.DataFrame) -> List[str]:
    """Detect weather-sensitive SKUs from YOUR actual data patterns (ZERO HARDCODING)."""
    weather_sensitive_skus = []
    
    logging.info("🔍 Analyzing YOUR actual SKU data for weather sensitivity...")
    
    # Method: Analyze your actual categories/names for temperature-related patterns
    if 'category' in skus_df.columns:
        actual_categories = skus_df['category'].dropna().astype(str).str.lower().unique()
        actual_sub_categories = skus_df['sub_category'].dropna().astype(str).str.lower().unique() if 'sub_category' in skus_df.columns else []
        actual_product_names = skus_df['product_name'].dropna().astype(str).str.lower().unique() if 'product_name' in skus_df.columns else []
        
        # Find temperature-related words in YOUR actual data
        temp_indicators = set()
        drink_indicators = set()
        
        # Analyze YOUR actual text for patterns
        all_text = list(actual_categories) + list(actual_sub_categories) + list(actual_product_names)
        for text in all_text:
            words = str(text).split()
            for word in words:
                # Find temperature-related words in YOUR data
                if any(indicator in word for indicator in ['temp', 'cold', 'hot', 'freez', 'ice', 'warm', 'cool', 'heat', 'frozen']):
                    temp_indicators.add(word)
                # Find drink-related words in YOUR data  
                if any(indicator in word for indicator in ['drink', 'beverage', 'soda', 'coffee', 'tea', 'juice', 'water', 'cola']):
                    drink_indicators.add(word)
        
        # Now find SKUs that match patterns from YOUR actual data
        for _, row in skus_df.iterrows():
            sku_text = ' '.join([
                str(row.get('category', '')),
                str(row.get('sub_category', '')),
                str(row.get('product_name', ''))
            ]).lower()
            
            # Check if this SKU matches patterns found in YOUR data
            is_weather_sensitive = any(word in sku_text for word in temp_indicators)
            is_drink_related = any(word in sku_text for word in drink_indicators)
            
            if is_weather_sensitive or is_drink_related:
                weather_sensitive_skus.append(row['sku'])
    
    logging.info(f"🌡️ Dynamically identified {len(weather_sensitive_skus)} weather-sensitive SKUs from YOUR actual data")
    return list(set(weather_sensitive_skus))  # Remove duplicates

# GEOLOCATION CACHE (Your existing code - keeping as-is)
_geocode_cache = {}

def city_to_coords(city: str) -> Optional[Tuple[float, float]]:
    """Convert city name to (lat, lon) once and cache it."""
    if not city or pd.isna(city):
        return None
    if city in _geocode_cache:
        return _geocode_cache[city]
    try:
        last_exc = None
        timeout = CONFIG.get("GEOCODE_TIMEOUT_SEC", 8)
        retries = CONFIG.get("GEOCODE_RETRIES", 2)
        geolocator = Nominatim(user_agent="ultimate_prediction_system", timeout=timeout)
        
        for attempt in range(retries + 1):
            try:
                location = geolocator.geocode(city)
                if location:
                    coords = (location.latitude, location.longitude)
                    _geocode_cache[city] = coords
                    return coords
                break
            except Exception as e:
                last_exc = e
                if attempt < retries:
                    import time as _time
                    _time.sleep(1.5 * (attempt + 1))
                else:
                    raise
        if last_exc:
            logging.warning(f"[Geocode] Attempts exhausted for {city}: {last_exc}")
    except Exception as e:
        logging.error(f"[Geocode] Failed to get coords for {city}: {e}")
    return None

# ===== WEATHER PROVIDERS =====
class BaseWeatherProvider:
    def get_temperature(self, date_obj: datetime, lat: float, lon: float) -> Optional[float]:
        raise NotImplementedError

class OpenMeteoWeatherProvider(BaseWeatherProvider):
    def __init__(self, timeout: int = CONFIG["API_TIMEOUT_SEC"]):
        self.api_url = "https://api.open-meteo.com/v1/forecast"
        self.timeout = timeout
        self.last_precip_inches = 0.0

    def get_temperature(self, date_obj: datetime, lat: float, lon: float) -> Optional[float]:
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,precipitation_sum",
            "start_date": date_obj.strftime("%Y-%m-%d"),
            "end_date": date_obj.strftime("%Y-%m-%d"),
            "timezone": "auto"
        }
        try:
            resp = requests.get(self.api_url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
            temps = daily.get("temperature_2m_max", [])
            precips = daily.get("precipitation_sum", [])
            if temps:
                precip_mm = float(precips[0]) if precips else 0.0
                self.last_precip_inches = round(precip_mm / 25.4, 2)
                return float(temps[0])
        except Exception as e:
            logging.warning(f"[Weather] OpenMeteo failed: {e}")
        return None

class WeatherAPIProvider(BaseWeatherProvider):
    def __init__(self, api_key: str, timeout: int = CONFIG["API_TIMEOUT_SEC"]):
        self.base_url = "http://api.weatherapi.com/v1/history.json"
        self.api_key = api_key
        self.timeout = timeout
        self.last_precip_inches = 0.0

    def get_temperature(self, date_obj: datetime, lat: float, lon: float) -> Optional[float]:
        try:
            params = {
                "key": self.api_key,
                "q": f"{lat},{lon}",
                "dt": date_obj.strftime("%Y-%m-%d")
            }
            resp = requests.get(self.base_url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            day_data = resp.json()["forecast"]["forecastday"][0]["day"]
            temp_c = day_data["avgtemp_c"]
            precip_mm = day_data.get("totalprecip_mm", 0.0)
            self.last_precip_inches = round(precip_mm / 25.4, 2)
            return float(temp_c)
        except Exception as e:
            logging.warning(f"[Weather] WeatherAPI.com failed: {e}")
        return None

def get_weather_provider(name: str) -> BaseWeatherProvider:
    if name == "open_meteo":
        return OpenMeteoWeatherProvider()
    if name == "weatherapi":
        return WeatherAPIProvider(api_key=os.environ.get("WEATHERAPI_KEY", ""))
    raise ValueError(f"Unknown weather provider {name}")

# ===== PROMOTIONS =====
class CSVPromotionsProvider:
    def __init__(self, file_path: str):
        if os.path.exists(file_path):
            self.df = pd.read_csv(file_path)
            self.df["date"] = pd.to_datetime(self.df["date"]).dt.date
        else:
            logging.warning(f"[Promotions] File not found: {file_path}")
            self.df = pd.DataFrame(columns=["date", "store_id", "sku", "promotion_type", "discount"])

    def get_promotion(self, date_obj: datetime, store_id: str, sku: str) -> Optional[Dict[str, Any]]:
        if self.df.empty:
            return None
        match = self.df[
            (self.df["date"] == date_obj.date()) &
            (self.df["store_id"] == store_id) &
            (self.df["sku"] == sku)
        ]
        if not match.empty:
            row = match.iloc[0]
            return {"type": row["promotion_type"], "discount": float(row["discount"])}
        return None

class FallbackPromotionsProvider:
    def __init__(self, primary_file, secondary_file):
        self.primary = CSVPromotionsProvider(primary_file)
        self.secondary = CSVPromotionsProvider(secondary_file)

    def get_promotion(self, date_obj: datetime, store_id: str, sku: str) -> Optional[Dict[str, Any]]:
        promo = self.primary.get_promotion(date_obj, store_id, sku)
        if promo:
            return promo
        return self.secondary.get_promotion(date_obj, store_id, sku)
        
# ===== PROMOTION FILE MONITOR =====
class PromotionFileHandler(FileSystemEventHandler):
    def __init__(self, prediction_system):
        self.prediction_system = prediction_system
        
    def on_modified(self, event):
        if event.src_path.endswith('.csv') and 'promotion' in event.src_path.lower():
            logging.info("🎯 Promotion file changed - triggering updates...")
            self.prediction_system.handle_promotion_change()
        

# ===== MAIN SYSTEM =====
class UltimatePredictionSystem:
    def __init__(self):
        self.db_lock = threading.Lock()
        self.weather_cache = {}
        self.model = joblib.load(CONFIG["MODEL_FILE"])
        self.metrics = joblib.load(CONFIG["METRICS_FILE"])
        self.stores_df = pd.read_csv(CONFIG["STORES_FILE"])
        self.skus_df = pd.read_csv(CONFIG["SKUS_FILE"])
        self.weather_provider_primary = get_weather_provider(CONFIG["WEATHER_PROVIDER"])
        self.weather_provider_secondary = get_weather_provider(CONFIG["WEATHER_SECONDARY_PROVIDER"])
        self.promotions_provider = FallbackPromotionsProvider(CONFIG["PROMO_FILE"], CONFIG["PROMO_SECONDARY_FILE"])
        self._weather_sensitive_skus = None
        self.db = DatabaseService()
        if CONFIG.get("AUTOMATION_ENABLED", False):
            self.start_automation()
        if CONFIG.get("DAILY_AUTO_RUN", False):
            self.start_monitoring_systems()
        logging.info(f"✅ Model loaded. Test R²: {self.metrics.get('test_r2', 'N/A')}")
        
        logging.info(f"📊 Loaded {len(self.stores_df)} stores and {len(self.skus_df)} SKUs")

       
                
    
    def get_weather_sensitive_skus(self) -> List[str]:
        """Get weather-sensitive SKUs using dynamic detection from YOUR actual data."""
        if self._weather_sensitive_skus is None:
            # Analyze YOUR actual SKU data for weather sensitivity
            self._weather_sensitive_skus = analyze_weather_sensitivity_from_actual_data(self.skus_df)
        return self._weather_sensitive_skus
    

    def get_weather_with_cache(self, date_obj: datetime, store_id: str) -> Optional[float]:
        smatch = self.stores_df[self.stores_df["store_id"] == store_id]
        if smatch.empty:
            logging.error(f"[Weather] Store not found for weather lookup: {store_id}")
            return None
        store_info = smatch.iloc[0]
        city = store_info.get("city")
        coords = city_to_coords(city)
        if not coords:
            logging.error(f"[Weather] No coords found for '{city}' (store {store_id})")
            return None
        lat, lon = coords
        key = (store_id, date_obj.strftime("%Y-%m-%d"))
        if key in self.weather_cache:
            return self.weather_cache[key]["temp"]
        temp = self.weather_provider_primary.get_temperature(date_obj, lat, lon)
        if temp is None:
            temp = self.weather_provider_secondary.get_temperature(date_obj, lat, lon)
        if temp is None and CONFIG["FAIL_WITHOUT_REAL_WEATHER"]:
            logging.error(f"[Weather] No real weather data for {store_id} ({city}) on {date_obj.date()}")
            return None
        self.weather_cache[key] = {"temp": temp}
        return temp

    def predict_single(self, date_obj: datetime, store_id: str, sku: str):
        # Safe store lookup
        smatch = self.stores_df[self.stores_df["store_id"] == store_id]
        if smatch.empty:
            logging.error(f"[Stores] Store not found: {store_id}")
            return None
        srow = smatch.iloc[0].to_dict()

        # Safe SKU lookup
        kmatch = self.skus_df[self.skus_df["sku"] == sku]
        if kmatch.empty:
            logging.error(f"[SKUs] SKU not found: {sku}")
            return None
        krow = kmatch.iloc[0].to_dict()  # critical fix: select first row before to_dict())  # critical fix: select first row before to_dict()

        # Weather
        temp_c = self.get_weather_with_cache(date_obj, store_id)
        if temp_c is None:
            return None

        # Promotions (safe default)
        promo = self.promotions_provider.get_promotion(date_obj, store_id, sku)
        if promo is None:
            if CONFIG.get("FAIL_WITHOUT_PROMO", True):
                logging.log(getattr(logging, CONFIG.get("PROMO_LOG_LEVEL", "INFO")),
                            f"[Promotions] No promo for {store_id}/{sku} on {date_obj.date()} (defaulting to None/0).")
            promo = {"type": "None", "discount": 0}

        # Features and prediction
        features = {
            "temperature_f": temp_c * 9 / 5 + 32,
            "discount": promo["discount"],
            "promotion": promo["type"],
            "year": date_obj.year,
            "month": date_obj.month,
            "quarter": (date_obj.month - 1) // 3 + 1,
            "day_of_week": date_obj.weekday(),
            "is_weekend": 1 if date_obj.weekday() >= 5 else 0,
            "is_holiday": get_holiday_indicator(date_obj),  # Simple default since you don't have holiday data
            "is_rainy": 0,  # Simple default
            "precipitation_inches": 0.0,  # Simple default
            "store_id": store_id,
            "sku": sku,
            "store_type": srow.get("store_type", "standard"),
            "city": srow.get("city", "unknown"),
            "size_sqft": float(srow.get("size_sqft", 2000)),  # reasonable default
            "state": srow.get("state", "TX"),
            "product_name": krow.get("product_name", "product"),
            "category": krow.get("category", "beverage"),
            "sub_category": krow.get("sub_category", "soft_drink"),
            "price": float(krow.get("price", 2.99)),
            "unit_price": float(krow.get("price", 2.99)),
            "supplier": krow.get("supplier", "supplier"),
            "stock_available": float(krow.get("stock_available", 50)),
            "revenue": 0.0,
            "is_promo": 1 if promo["type"] != "None" else 0,
            "discount_percent": promo["discount"],
# EXISTING features stay the same, ADD these new ones:

# CHANGE #5: Enhanced time features (matching training exactly)
            "day_of_month": date_obj.day,
            "week_of_year": date_obj.isocalendar()[1],
            "is_month_start": 1 if date_obj.day <= 3 else 0,
            "is_month_end": 1 if date_obj.day >= 28 else 0,
            "is_payday": 1 if date_obj.day in [15, 30] else 0,

            # CHANGE #5: Business intelligence features (dynamic - no hardcoding)
            "performance_tier": self.get_store_performance_tier(store_id),
            "lifecycle_stage": self.get_product_lifecycle_stage(sku),
            "cross_sell_category": self.get_cross_sell_category(krow.get("category", "Other")),
            "price_per_unit": float(krow.get("price", 2.99)),
            "product_age_days": 365,  # Default

            # CHANGE #5: Lag features (critical for model performance)
            "quantity_sold_lag_1": self.get_recent_sales(store_id, sku, 1),
            "quantity_sold_lag_7": self.get_recent_sales(store_id, sku, 7),
            "quantity_sold_lag_30": self.get_recent_sales(store_id, sku, 30),
            "quantity_sold_rolling_mean_1": self.get_rolling_average(store_id, sku, 1),
            "quantity_sold_rolling_mean_7": self.get_rolling_average(store_id, sku, 7),
            "quantity_sold_rolling_mean_30": self.get_rolling_average(store_id, sku, 30),            
            "stock_available_y": float(krow.get("stock_available", 50)),
            "unit_price_x": float(krow.get("price", 2.99)),
            "unit_price_y": float(krow.get("price", 2.99)),
            "price_change": 0.0          
        }
        pred_units = max(0.0, float(self.model.predict(pd.DataFrame([features]))[0]))

        return {
            "date": date_obj.strftime("%Y-%m-%d"),
            "store_id": store_id,
            "sku": sku,
            "predicted_units": pred_units,
            "temperature": features["temperature_f"],
            "promotion": promo["type"],
            "discount": promo["discount"],
            "revenue": pred_units * float(krow.get("price", 0.0)),
            "store_type": srow.get("store_type", "Unknown"),
            "city": srow.get("city", "Unknown"),
            "category": krow.get("category", "Unknown")
        }
        
        
    def get_store_performance_tier(self, store_id: str) -> str:
        """Get store performance tier dynamically from YOUR data."""
        try:
            store_info = self.stores_df[self.stores_df["store_id"] == store_id].iloc[0]
            size_sqft = float(store_info.get("size_sqft", 2500))
        
        # Calculate thresholds from YOUR actual data
            if not hasattr(self, '_size_thresholds'):
                sizes = self.stores_df['size_sqft'].astype(float) if 'size_sqft' in self.stores_df.columns else pd.Series([2500])
                self._size_thresholds = {
                    'high': sizes.quantile(0.67),    # Top 33%
                    'medium': sizes.quantile(0.33)   # Middle 33%
            }
        
            if size_sqft >= self._size_thresholds['high']:
                return "High"
            elif size_sqft >= self._size_thresholds['medium']:
                return "Medium"
            else:
                return "Low"
        except:
            return "Medium"  # Safe default

    def get_product_lifecycle_stage(self, sku: str) -> str:
        """Get product lifecycle stage from YOUR data."""
        try:
            sku_info = self.skus_df[self.skus_df["sku"] == sku].iloc[0]
            category = str(sku_info.get("category", "")).lower()
            
            if any(word in category for word in ['new', 'limited', 'launch']):
                return "New"
            elif any(word in category for word in ['premium', 'select', 'special']):
                return "Growth"
            elif any(word in category for word in ['classic', 'original', 'traditional']):
                return "Mature"
            else:
                return "Mature"
        except:
            return "Mature"

    def get_cross_sell_category(self, category: str) -> str:
        """Get cross-sell category from YOUR data patterns."""
        if not hasattr(self, '_cross_sell_map'):
            # Build mapping from YOUR actual data
            self._cross_sell_map = {}
            categories = self.skus_df['category'].value_counts() if 'category' in self.skus_df.columns else pd.Series()
            
            for cat in categories.index:
                cat_lower = str(cat).lower()
                # Simple business logic mapping
                if any(word in cat_lower for word in ['beverage', 'drink', 'soda']):
                    self._cross_sell_map[cat] = 'Snacks'
                elif any(word in cat_lower for word in ['food', 'snack']):
                    self._cross_sell_map[cat] = 'Beverages'
                else:
                    self._cross_sell_map[cat] = 'Other'
        
        return self._cross_sell_map.get(category, 'Other')

    def get_recent_sales(self, store_id: str, sku: str, days_back: int) -> float:
        """Get recent sales for lag features."""
        return self.db.get_recent_sales(store_id, sku, days_back)

    def get_rolling_average(self, store_id: str, sku: str, window_days: int) -> float:
        """Get rolling average for lag features."""
        return self.db.get_rolling_average(store_id, sku, window_days)


    def store_predictions_batch(self, records):
        """Store predictions in database"""
        if not records:
            return
        self.db.save_predictions_batch(records)
        # Check for stockout alerts
        check_and_alert(records)
     

    def export_predictions_to_csv(self):
        """Export all predictions from database to CSV file."""
        try:
            export_path = os.path.join(CONFIG["EXPORT_DIR"], CONFIG["EXPORT_FILENAME"])
            df = self.db.export_to_dataframe()
            df.to_csv(export_path, index=False)
            logging.info(f"✅ Predictions exported to: {export_path}")
            logging.info(f"📊 Total records exported: {len(df)}")
        except Exception as e:
            logging.error(f"❌ Failed to export predictions to CSV: {e}")


    def start_monitoring_systems(self):
        """Start all background monitoring threads"""
        if CONFIG.get("DAILY_AUTO_RUN", False):
            self.start_daily_scheduler()
            self.start_weather_monitor()
            logging.info("🚀 Daily scheduler and weather monitoring started!")
           
            

    def start_daily_scheduler(self):
        """Start automated daily predictions at configured time"""
        def daily_scheduler():
            while True:
                now = datetime.now()
                target_hour = CONFIG.get("AUTO_RUN_HOUR", 6)
                
                if now.hour == target_hour and now.minute == 0:
                    logging.info("⏰ Starting daily automated predictions...")
                    self.run_daily_business_predictions()
                    time.sleep(60)  # Prevent double-run
                    
                time.sleep(30)  # Check every 30 seconds
                
        thread = threading.Thread(target=daily_scheduler, daemon=True)
        thread.start()
        
    def run_daily_business_predictions(self):
        """Generate next 7 days predictions for all stores/SKUs"""
        try:
            # Silence console logging during auto-predictions
            original_level = logging.getLogger().level
            logging.getLogger().setLevel(logging.WARNING)
            
            today = datetime.now().date()
            days_ahead = CONFIG.get("PREDICTION_DAYS_AHEAD", 7)
            start_date = today + timedelta(days=1)  # Tomorrow
            end_date = today + timedelta(days=days_ahead)
            
            # Run predictions silently
            self.predict_date_range(
                datetime.combine(start_date, datetime.min.time()),
                datetime.combine(end_date, datetime.min.time())
            )
            
            # Restore original logging level
            logging.getLogger().setLevel(original_level)
            
            # Log to file only
            os.makedirs('logs', exist_ok=True)
            with open('logs/daily_predictions.log', 'a') as f:
                f.write(f"{datetime.now()} - Generated {days_ahead}-day predictions\n")
            
        except Exception as e:
            logging.error(f"❌ Daily predictions failed: {e}")

    def start_weather_monitor(self):
        """Monitor weather changes and update predictions"""
        def weather_monitor():
            bg_logger = logging.getLogger('background')  # Use background logger
            while True:
                try:
                    self.check_weather_changes()
                    interval = CONFIG.get("WEATHER_CHECK_INTERVAL", 3600)
                    time.sleep(interval)
                except Exception as e:
                    bg_logger.error(f"Weather monitor error: {e}")
                    time.sleep(300)
                    
        thread = threading.Thread(target=weather_monitor, daemon=True)
        thread.start()
        # Log to console only once
        logging.info("🌡️ Weather monitoring started!")
    

    def check_weather_changes(self):
        """Check weather changes for ALL stores and weather-sensitive SKUs"""
        threshold = CONFIG.get("TEMP_CHANGE_THRESHOLD", 3.0)
        
        # Monitor ALL stores for weather changes
        all_stores = self.stores_df["store_id"].tolist()
        # CHANGE #2: Use dynamic weather-sensitive SKUs from YOUR actual data
        weather_sensitive_skus = self.get_weather_sensitive_skus()        
        for store_id in all_stores:  # ALL 15 stores
            for days_ahead in range(1, 4):  # Next 3 critical days
                date_obj = datetime.now() + timedelta(days=days_ahead)
                
                try:
                    # Get current weather forecast
                    current_temp = self.get_weather_with_cache(date_obj, store_id)
                    if current_temp is None:
                        continue
                        
                    # Get stored temperature from database
                    stored_temp = self.get_stored_temperature(date_obj, store_id)
                    if stored_temp is None:
                        continue
                        
                    # Check if significant change
                    temp_diff = abs(current_temp - stored_temp)
                    if temp_diff > threshold:
                        bg_logger = logging.getLogger('background')
                        bg_logger.info(f"🌡️ Weather alert: {store_id} on {date_obj.date()} - {temp_diff:.1f}°F change")
                        self.update_weather_affected_predictions(store_id, date_obj, weather_sensitive_skus)
                        
                except Exception as e:
                    logging.warning(f"Weather check failed for {store_id}: {e}")


    def get_stored_temperature(self, date_obj, store_id):
        """Get temperature from existing prediction in database"""
        return self.db.get_stored_temperature(date_obj, store_id)


    def update_weather_affected_predictions(self, store_id, date_obj, sku_list):
        """CHANGE #3: Batch updates - collect all in list and save together."""
        
        # CHANGE #3: Collect all updates in list first
        prediction_updates = []
        updated_count = 0
        
        for sku in sku_list:
            if sku in self.skus_df["sku"].values:
                try:
                    # Generate new prediction with current weather
                    prediction = self.predict_single(date_obj, store_id, sku)
                    if prediction:
                        prediction_updates.append(prediction)  # ADD to list instead of saving immediately
                        updated_count += 1
                        
                except Exception as e:
                    logging.warning(f"Failed to update prediction for {store_id}/{sku}: {e}")
        
        # CHANGE #3: Save all updates together in batch instead of one by one
        if prediction_updates:
            self.store_predictions_batch(prediction_updates)  # BATCH SAVE
            logging.info(f"🔄 Batch updated {updated_count} predictions for {store_id} on {date_obj.date()}")
            # Export updated predictions to CSV
            self.export_predictions_to_csv()
        
        return updated_count
        

    def predict_date_range(self, start_date: datetime, end_date: datetime, store_ids=None, skus=None):
        """Generate predictions for date range - FIXED to use specific stores/SKUs."""
        
        # Handle input parameters correctly
        if store_ids is None:
            store_ids = self.stores_df["store_id"].tolist()
        elif isinstance(store_ids, str):
            store_ids = [store_ids]  # Convert single string to list
        
        if skus is None:
            skus = self.skus_df["sku"].tolist()
        elif isinstance(skus, str):
            skus = [skus]  # Convert single string to list
        
        # Debug output
        logging.info(f"📅 Generating predictions from {start_date.date()} to {end_date.date()}")
        logging.info(f"🏪 Stores: {len(store_ids)} - {store_ids}")
        logging.info(f"📦 SKUs: {len(skus)} - {skus}")
        
        batch = []
        total_predictions = 0
        
        # Generate predictions for each combination
        for d in pd.date_range(start_date, end_date):
            for sid in store_ids:
                for sku in skus:
                    try:
                        r = self.predict_single(d.to_pydatetime(), sid, sku)
                        if r:
                            batch.append(r)
                            total_predictions += 1
                            
                            # Process in batches
                            if len(batch) >= CONFIG["BATCH_SIZE"]:
                                self.store_predictions_batch(batch)
                                batch.clear()
                                
                    except Exception as e:
                        logging.warning(f"Failed to predict for {sid}/{sku} on {d.date()}: {e}")
        
        # Store remaining predictions
        if batch:
            self.store_predictions_batch(batch)
        
        # Export to CSV
        self.export_predictions_to_csv()
        
        logging.info(f"✅ Generated {total_predictions} predictions for specified stores/SKUs")
        print(f"✅ Generated {total_predictions} predictions (Expected: {len(store_ids)} × {len(skus)} × {len(pd.date_range(start_date, end_date))} = {len(store_ids) * len(skus) * len(pd.date_range(start_date, end_date))})")
    
   
            
    def start_automation(self):
        def monitor():
            while True:
                today = datetime.now().date()
                self.predict_date_range(datetime.combine(today, datetime.min.time()),
                datetime.combine(today, datetime.min.time()))
                threading.Event().wait(CONFIG["AUTOMATION_INTERVAL_SEC"])
        threading.Thread(target=monitor, daemon=True).start()
        
        
     

   

# ===== INTERACTIVE MENU =====

if __name__ == "__main__":
    # CHANGE #6: CRYSTAL CLEAR object creation - no confusion!
    print("🚀 Ultimate Prediction System - Enhanced Version")
    print("=" * 60)
    print("📋 Features: Dynamic weather detection | Real holidays | Batch updates")
    print("=" * 60)
    
    try:
        # CLEAR OBJECT CREATION (CHANGE #6)
        ups = UltimatePredictionSystem()
        #ups.run_daily_business_predictions()
        ups.start_monitoring_systems()  # Start background threads instead

        print("✅ System initialized successfully!")
        print(f"📊 Weather-sensitive SKUs detected from YOUR data: {len(ups.get_weather_sensitive_skus())}")
        
    except Exception as e:
        print(f"❌ System initialization failed: {e}")
        exit(1)
    
    # Interactive menu with CLEAR method calls using 'ups' object
    while True:
        try:
            print("\n📋 = Ultimate Prediction System Menu =")
            print("1. Predict whole year")
            print("2. Predict date range (with optional store/SKU)")
            print("3. Predict specific dates list (with optional store/SKU)")
            print("4. Update weather-affected predictions for specific store/date")
            print("5. Export current predictions to CSV")
            print("6. Show weather-sensitive SKUs (from YOUR data)")
            print("7. Exit")
            choice = input("👉 Enter choice (1-7): ").strip()
            
        except KeyboardInterrupt:
            print("\n👋 Exiting…")
            break

        if choice == "1":
            try:
                year = int(input("📅 Enter year: "))
                # CLEAR METHOD CALL using ups object
                ups.predict_date_range(datetime(year, 1, 1), datetime(year, 12, 31))
                print("✅ Year predictions completed!")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "2":
            try:
                start = datetime.strptime(input("📅 Start date (YYYY-MM-DD): "), "%Y-%m-%d")
                end = datetime.strptime(input("📅 End date (YYYY-MM-DD): "), "%Y-%m-%d")
                store_in = input("🏪 Store IDs (comma, blank=all): ").strip()
                sku_in = input("📦 SKUs (comma, blank=all): ").strip()
                store_ids = [s.strip() for s in store_in.split(",")] if store_in else None
                skus = [s.strip() for s in sku_in.split(",")] if sku_in else None
                
                # CLEAR METHOD CALL using ups object
                ups.predict_date_range(start, end, store_ids, skus)
                print("✅ Date range predictions completed!")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "3":
            try:
                datestr = input("📅 Enter dates separated by commas: ").strip()
                dates = [datetime.strptime(d.strip(), "%Y-%m-%d") for d in datestr.split(",") if d.strip()]
                
                # CLEAR METHOD CALL using ups object
                ups.predict_date_range(min(dates), max(dates))
                print("✅ Specific dates predictions completed!")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "4":
            try:
                store_id = input("🏪 Store ID: ").strip()
                date_str = input("📅 Date (YYYY-MM-DD): ").strip()
                date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                
                # CLEAR METHOD CALL using ups object - shows CHANGE #2 and #3
                weather_skus = ups.get_weather_sensitive_skus()
                updated_count = ups.update_weather_affected_predictions(store_id, date_obj, weather_skus)
                print(f"✅ Updated {updated_count} weather-affected predictions!")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "5":
            try:
                # CLEAR METHOD CALL using ups object
                ups.export_predictions_to_csv()
                print("✅ Export completed!")
            except Exception as e:
                print(f"❌ Export error: {e}")
                
        elif choice == "6":
            try:
                # CLEAR METHOD CALL using ups object - shows CHANGE #2
                weather_skus = ups.get_weather_sensitive_skus()
                print(f"🌡️ Weather-sensitive SKUs detected from YOUR data ({len(weather_skus)}):")
                for i, sku in enumerate(weather_skus[:10]):  # Show first 10
                    print(f"  {i+1}. {sku}")
                if len(weather_skus) > 10:
                    print(f"  ... and {len(weather_skus) - 10} more")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "7":
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice")