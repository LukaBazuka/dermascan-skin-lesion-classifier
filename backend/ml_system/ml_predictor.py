#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DermaScan AI - ML Predictor
Integrirani ML sustav za predviđanje u Django aplikaciji
"""

import os
import numpy as np
import cv2
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DermaScanMLPredictor:
    def __init__(self, models_path=None):
        if models_path is None:
            # Koristi apsolutnu putanju - sada je u backend/ml_system
            current_dir = os.path.dirname(os.path.abspath(__file__))
            models_path = os.path.join(current_dir, "models")
        self.models_path = models_path
        self.models = {}
        self.scaler = None
        self.metadata = {}
        self.best_model_name = None
        self.is_loaded = False
        
    def load_models(self):
        """Učitava spremljene modele i komponente"""
        try:
            print("🔍 Učitavanje ML modela...")
            
            # Učitaj metapodatke
            metadata_path = os.path.join(self.models_path, "metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                self.best_model_name = self.metadata.get('best_model', 'Random Forest')
                print(f"   ✅ Najbolji model: {self.best_model_name}")
            
            # Učitaj scaler (StandardScaler umjesto RobustScaler)
            scaler_path = os.path.join(self.models_path, "scaler.joblib")
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                print("   ✅ StandardScaler učitan")
            
            # Učitaj sve modele
            model_files = {
                'Random Forest': 'random_forest.joblib',
                'Gradient Boosting': 'gradient_boosting.joblib',
                'Extra Trees': 'extra_trees.joblib',
                'Decision Tree': 'decision_tree.joblib',
                'SVM': 'svm.joblib',
                'Logistic Regression': 'logistic_regression.joblib',
                'K-Nearest Neighbors': 'k_nearest_neighbors.joblib',
                'Naive Bayes': 'naive_bayes.joblib',
                'Voting Ensemble': 'voting_ensemble.joblib'
            }
            
            for model_name, filename in model_files.items():
                model_path = os.path.join(self.models_path, filename)
                if os.path.exists(model_path):
                    self.models[model_name] = joblib.load(model_path)
                    print(f"   ✅ {model_name} učitan")
            
            if self.models:
                self.is_loaded = True
                print("✅ Svi modeli uspješno učitani!")
                return True
            else:
                print("❌ Nisu pronađeni spremljeni modeli!")
                return False
                
        except Exception as e:
            print(f"❌ Greška pri učitavanju modela: {e}")
            return False
    
    def extract_basic_features(self, img):
        """Ekstraktira osnovne značajke iz slike (ista logika kao simple_ml_engine.py)"""
        features = []
        
        # 1. Boja - osnovne statistike
        for channel in range(3):  # RGB
            channel_data = img[:, :, channel]
            features.extend([
                np.mean(channel_data), np.std(channel_data), np.var(channel_data),
                np.median(channel_data), np.max(channel_data), np.min(channel_data)
            ])
        
        # 2. HSV boja
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        for channel in range(3):
            channel_data = hsv[:, :, channel]
            features.extend([
                np.mean(channel_data), np.std(channel_data),
                np.median(channel_data), np.max(channel_data), np.min(channel_data)
            ])
        
        # 3. Grayscale za teksturne značajke
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # 4. Osnovne gradijent značajke
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        features.extend([
            np.mean(grad_x), np.std(grad_x), np.mean(grad_y), np.std(grad_y),
            np.mean(grad_magnitude), np.std(grad_magnitude)
        ])
        
        # 5. Osnovne histogram značajke
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hist = hist.flatten() / hist.sum()
        features.extend(hist)
        
        # 6. Osnovne statističke značajke
        features.extend([
            np.mean(gray), np.std(gray), np.var(gray),
            np.max(gray), np.min(gray), np.median(gray)
        ])
        
        return np.array(features, dtype=np.float32)
    
    def preprocess_image(self, image_path):
        """Preprocesira sliku za predviđanje"""
        try:
            # Učitaj sliku
            img = cv2.imread(image_path)
            if img is None:
                return None, "Greška pri učitavanju slike"
            
            # Preprocesiraj sliku (ista logika kao simple_ml_engine.py)
            img = cv2.resize(img, (64, 64))  # Smanjeno za brzinu
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            
            # Ekstraktiraj značajke
            features = self.extract_basic_features(img)
            features = features.reshape(1, -1)
            
            # Primijeni skaliranje (StandardScaler)
            if self.scaler is not None:
                features = self.scaler.transform(features)
            
            return features, None
            
        except Exception as e:
            return None, str(e)
    
    def predict_single_image(self, image_path, use_ensemble=True, selected_model=None):
        """Predviđa klasu za jednu sliku"""
        if not self.is_loaded:
            return None, "Modeli nisu učitani"
        
        try:
            # Preprocesiraj sliku
            features, error = self.preprocess_image(image_path)
            if error:
                return None, error
            
            # Odaberi model za predviđanje
            if selected_model and selected_model in self.models:
                # Koristi odabrani model
                model_name = selected_model
                model = self.models[selected_model]
            elif use_ensemble and 'Voting Ensemble' in self.models:
                # Koristi ensemble model
                model_name = 'Voting Ensemble'
                model = self.models['Voting Ensemble']
            elif self.best_model_name and self.best_model_name in self.models:
                # Koristi najbolji model
                model_name = self.best_model_name
                model = self.models[self.best_model_name]
            else:
                # Koristi prvi dostupan model
                model_name = list(self.models.keys())[0]
                model = self.models[model_name]
            
            # Napravi predviđanje
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Izračunaj confidence score kao postotak (0-100)
            confidence_percentage = float(max(probability)) * 100
            
            # Kreiraj rezultat
            result = {
                'prediction': 'benign' if prediction == 0 else 'malignant',
                'confidence': confidence_percentage,  # Sada je u postocima (0-100)
                'model_used': model_name,
                'probabilities': {
                    'benign': float(probability[0]) * 100,  # U postocima
                    'malignant': float(probability[1]) * 100  # U postocima
                },
                'timestamp': datetime.now().isoformat(),
                'image_path': image_path
            }
            
            return result, None
            
        except Exception as e:
            return None, str(e)
    
    def predict_with_all_models(self, image_path):
        """Predviđa svi modeli i vraća usporedbu"""
        if not self.is_loaded:
            return None, "Modeli nisu učitani"
        
        try:
            # Preprocesiraj sliku
            features, error = self.preprocess_image(image_path)
            if error:
                return None, error
            
            # Predviđi svi modeli
            predictions = {}
            
            for model_name, model in self.models.items():
                try:
                    prediction = model.predict(features)[0]
                    probability = model.predict_proba(features)[0]
                    
                    # Izračunaj confidence score kao postotak (0-100)
                    confidence_percentage = float(max(probability)) * 100
                    
                    predictions[model_name] = {
                        'prediction': 'benign' if prediction == 0 else 'malignant',
                        'confidence': confidence_percentage,  # U postocima (0-100)
                        'probabilities': {
                            'benign': float(probability[0]) * 100,  # U postocima
                            'malignant': float(probability[1]) * 100  # U postocima
                        }
                    }
                except Exception as e:
                    predictions[model_name] = {
                        'error': str(e)
                    }
            
            # Dodaj metapodatke
            result = {
                'predictions': predictions,
                'timestamp': datetime.now().isoformat(),
                'image_path': image_path,
                'metadata': self.metadata
            }
            
            return result, None
            
        except Exception as e:
            return None, str(e)
    
    def get_model_performance(self, model_name=None):
        """Vraća performanse modela iz metapodataka"""
        if not self.metadata:
            return None
        
        performance = self.metadata.get('model_performance', {})
        
        if model_name is None:
            # Vraća sve performanse
            return performance
        else:
            # Vraća performanse specifičnog modela
            if model_name in performance:
                return {
                    'model_name': model_name,
                    'performance': performance[model_name]
                }
            return None
    
    def get_best_model_info(self):
        """Vraća informacije o najboljem modelu"""
        if not self.metadata:
            return None
        
        best_model = self.metadata.get('best_model', 'Unknown')
        performance = self.metadata.get('model_performance', {})
        
        if best_model in performance:
            return {
                'model_name': best_model,
                'performance': performance[best_model]
            }
        
        return None

def create_predictor():
    """Kreira i učitava ML predictor"""
    predictor = DermaScanMLPredictor()
    
    if predictor.load_models():
        print("✅ ML Predictor uspješno kreiran i učitani modeli!")
        return predictor
    else:
        print("❌ Greška pri učitavanju ML modela!")
        return None

# Globalna instanca predictor-a
_ml_predictor = None

def get_ml_predictor():
    """Vraća globalnu instancu ML predictor-a"""
    global _ml_predictor
    
    if _ml_predictor is None:
        _ml_predictor = create_predictor()
    
    return _ml_predictor

def predict_mole(image_path):
    """Glavna funkcija za predviđanje madeža"""
    predictor = get_ml_predictor()
    
    if predictor is None:
        return {
            'error': 'ML modeli nisu dostupni',
            'prediction': 'unknown',
            'confidence': 0.0
        }
    
    # Koristi najbolji model umjesto ensemble-a
    result, error = predictor.predict_single_image(image_path, use_ensemble=False)
    
    if error:
        return {
            'error': error,
            'prediction': 'unknown',
            'confidence': 0.0
        }
    
    return result

if __name__ == "__main__":
    # Test funkcija
    predictor = create_predictor()
    
    if predictor:
        print("✅ ML Predictor testiran!")
        print(f"Učitani modeli: {list(predictor.models.keys())}")
        print(f"Najbolji model: {predictor.best_model_name}")
    else:
        print("❌ ML Predictor test neuspješan!")
