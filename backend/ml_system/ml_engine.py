#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DermaScan AI - ML Engine
Napredni ML sustav za analizu madeža s tuniranim modelima
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, cross_val_score, RandomizedSearchCV, 
    StratifiedKFold, learning_curve
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    ExtraTreesClassifier, VotingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, MinMaxScaler
)
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, roc_auc_score
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import cv2
import joblib
import warnings
from scipy import stats
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# Postavljanje za bolje vizualizacije
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

class DermaScanMLEngine:
    def __init__(self, data_path="podaci", models_path="ml_system/models"):
        self.data_path = data_path
        self.models_path = models_path
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.results = {}
        self.feature_importance = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
        # Kreiraj direktorije ako ne postoje
        os.makedirs(self.models_path, exist_ok=True)
        os.makedirs("ml_system/results", exist_ok=True)
        os.makedirs("ml_system/visualizations", exist_ok=True)
        
    def load_and_preprocess_data(self):
        """Učitava i preprocesira podatke s naprednim tehnikama"""
        print("🔍 Učitavanje i napredno preprocesiranje podataka...")
        
        # Učitaj slike i oznake
        images = []
        labels = []
        
        # Benigni slike (klasa 0)
        benign_path = os.path.join(self.data_path, "train", "benign")
        if os.path.exists(benign_path):
            for img_file in os.listdir(benign_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(benign_path, img_file)
                    try:
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.resize(img, (224, 224))
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            img = img.astype(np.float32) / 255.0
                            images.append(img)
                            labels.append(0)  # Benigni
                    except Exception as e:
                        print(f"Greška pri učitavanju {img_file}: {e}")
        
        # Maligni slike (klasa 1)
        malignant_path = os.path.join(self.data_path, "train", "malignant")
        if os.path.exists(malignant_path):
            for img_file in os.listdir(malignant_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(malignant_path, img_file)
                    try:
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.resize(img, (224, 224))
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            img = img.astype(np.float32) / 255.0
                            images.append(img)
                            labels.append(1)  # Maligni
                    except Exception as e:
                        print(f"Greška pri učitavanju {img_file}: {e}")
        
        if not images:
            print("❌ Nisu pronađene slike u folderu podaci/")
            return False
            
        print(f"✅ Učitano {len(images)} slika")
        print(f"   - Benigni: {labels.count(0)}")
        print(f"   - Maligni: {labels.count(1)}")
        
        # Ekstraktiraj napredne značajke
        features = []
        for img in images:
            feature_vector = self.extract_advanced_features(img)
            features.append(feature_vector)
        
        # Konvertuj u numpy array
        X = np.array(features)
        y = np.array(labels)
        
        # Napredno preprocesiranje
        X = self.advanced_preprocessing(X)
        
        # Podijeli na train/test s stratifikacijom
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Feature selection
        self.X_train, self.X_test = self.select_best_features(self.X_train, self.y_train, self.X_test)
        
        # Standardizacija
        self.X_train, self.X_test = self.advanced_scaling(self.X_train, self.X_test)
        
        print(f"✅ Podaci podijeljeni na train/test: {self.X_train.shape[0]}/{self.X_test.shape[0]}")
        print(f"✅ Dimenzije značajki: {self.X_train.shape[1]}")
        return True
    
    def extract_advanced_features(self, img):
        """Ekstraktira napredne značajke iz slike"""
        features = []
        
        # 1. Boja - napredne statistike
        for channel in range(3):  # RGB
            channel_data = img[:, :, channel]
            features.extend([
                np.mean(channel_data), np.std(channel_data), np.var(channel_data),
                np.median(channel_data), np.max(channel_data), np.min(channel_data),
                stats.skew(channel_data), stats.kurtosis(channel_data),
                np.percentile(channel_data, [25, 50, 75, 90, 95])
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
        
        # 4. Napredne gradijent značajke
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        grad_direction = np.arctan2(grad_y, grad_x)
        
        features.extend([
            np.mean(grad_x), np.std(grad_x), np.mean(grad_y), np.std(grad_y),
            np.mean(grad_magnitude), np.std(grad_magnitude),
            np.mean(grad_direction), np.std(grad_direction)
        ])
        
        # 5. Napredne histogram značajke (smanjeno)
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
        hist = hist.flatten() / hist.sum()
        features.extend(hist)  # 64 binova
        
        # 6. GLCM-like značajke (proširene)
        features.extend([
            np.mean(gray), np.std(gray), np.var(gray),
            np.max(gray), np.min(gray), np.median(gray),
            stats.skew(gray), stats.kurtosis(gray),
            np.percentile(gray, [10, 25, 50, 75, 90])
        ])
        
        # 7. Haralick-like značajke (proširene)
        features.extend([
            np.mean(np.abs(grad_x)), np.std(np.abs(grad_x)),
            np.mean(np.abs(grad_y)), np.std(np.abs(grad_y)),
            np.mean(grad_magnitude), np.std(grad_magnitude),
            np.var(grad_magnitude), np.max(grad_magnitude)
        ])
        
        # 8. Lokalne binarne značajke (LBP-like) - fiksna duljina
        lbp_features = self.extract_lbp_features(gray)
        features.extend(lbp_features)
        
        # 9. Gabor filter značajke - fiksna duljina
        gabor_features = self.extract_gabor_features(gray)
        features.extend(gabor_features)
        
        # Konvertuj u numpy array i osiguraj konzistentnu duljinu
        features = np.array(features, dtype=np.float32)
        
        return features
    
    def extract_lbp_features(self, gray_img):
        """Ekstraktira LBP-like značajke"""
        features = []
        height, width = gray_img.shape
        
        # Pojednostavljena LBP implementacija - uzmi samo sample za brzinu
        step = max(1, min(height, width) // 50)  # Uzmi svaki N-ti piksel
        
        for i in range(1, height-1, step):
            for j in range(1, width-1, step):
                center = gray_img[i, j]
                code = 0
                if gray_img[i-1, j-1] > center: code |= 1
                if gray_img[i-1, j] > center: code |= 2
                if gray_img[i-1, j+1] > center: code |= 4
                if gray_img[i, j+1] > center: code |= 8
                if gray_img[i+1, j+1] > center: code |= 16
                if gray_img[i+1, j] > center: code |= 32
                if gray_img[i+1, j-1] > center: code |= 64
                if gray_img[i, j-1] > center: code |= 128
                features.append(code)
        
        # Vraćamo samo statistike LBP kodova
        if features:
            return [np.mean(features), np.std(features), np.median(features)]
        return [0, 0, 0]
    
    def extract_gabor_features(self, gray_img):
        """Ekstraktira Gabor filter značajke"""
        features = []
        
        # Gabor filteri s različitim frekvencijama i orijentacijama
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        for freq in frequencies:
            for angle in angles:
                kernel = cv2.getGaborKernel((21, 21), 5, angle, 2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
                filtered = cv2.filter2D(gray_img, cv2.CV_8UC3, kernel)
                features.extend([np.mean(filtered), np.std(filtered)])
        
        return features
    
    def advanced_preprocessing(self, X):
        """Napredno preprocesiranje podataka"""
        print("   🔧 Napredno preprocesiranje...")
        
        # Uklanjanje outliera
        X_clean = self.remove_outliers(X)
        
        # Normalizacija
        X_normalized = self.normalize_features(X_clean)
        
        return X_normalized
    
    def remove_outliers(self, X, threshold=3):
        """Uklanja outlier-e koristeći Z-score"""
        z_scores = np.abs(stats.zscore(X))
        mask = (z_scores < threshold).all(axis=1)
        return X[mask]
    
    def normalize_features(self, X):
        """Normalizira značajke"""
        # Min-Max normalizacija
        X_min = X.min(axis=0)
        X_max = X.max(axis=0)
        X_normalized = (X - X_min) / (X_max - X_min + 1e-8)
        return X_normalized
    
    def select_best_features(self, X_train, y_train, X_test, n_features=100):
        """Odabire najbolje značajke"""
        print(f"   🔧 Odabir najboljih {n_features} značajki...")
        
        if X_train.shape[1] <= n_features:
            return X_train, X_test
        
        # Koristi ANOVA F-test za odabir značajki
        selector = SelectKBest(score_func=f_classif, k=n_features)
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        
        # Spremi selector za kasnije korištenje
        self.feature_selectors['anova'] = selector
        
        print(f"      Odabrano {X_train_selected.shape[1]} značajki od {X_train.shape[1]}")
        return X_train_selected, X_test_selected
    
    def advanced_scaling(self, X_train, X_test):
        """Napredno skaliranje značajki"""
        print("   🔧 Napredno skaliranje...")
        
        # Koristi RobustScaler koji je otporan na outlier-e
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers['robust'] = scaler
        return X_train_scaled, X_test_scaled
    
    def train_models(self):
        """Trenira sve ML modele s naprednim tehnikama"""
        print("\n🚀 Treniranje ML modela s naprednim tehnikama...")
        
        # Definiranje modela s proširenim hiperparametrima
        models_config = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [200, 300, 400, 500],
                    'max_depth': [15, 20, 25, None],
                    'min_samples_split': [2, 5, 10, 15],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'bootstrap': [True, False]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [200, 300, 400],
                    'learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'max_depth': [5, 7, 9, 11],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'Extra Trees': {
                'model': ExtraTreesClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [200, 300, 400],
                    'max_depth': [15, 20, 25, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                }
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10, 15],
                    'min_samples_leaf': [1, 2, 4],
                    'criterion': ['gini', 'entropy'],
                    'splitter': ['best', 'random']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'kernel': ['rbf', 'linear', 'poly'],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'degree': [2, 3, 4]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=42, max_iter=2000, n_jobs=-1),
                'params': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2', 'elasticnet'],
                    'solver': ['liblinear', 'saga'],
                    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
                }
            },
            'K-Nearest Neighbors': {
                'model': KNeighborsClassifier(n_jobs=-1),
                'params': {
                    'n_neighbors': [3, 5, 7, 9, 11, 13],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan', 'minkowski'],
                    'p': [1, 2, 3]
                }
            },
            'Naive Bayes': {
                'model': GaussianNB(),
                'params': {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
                }
            }
        }
        
        # Treniranje svakog modela
        for name, config in models_config.items():
            print(f"   🔧 Treniranje {name}...")
            
            if config['params']:
                # Randomized search za brže pronalaženje optimalnih parametara
                random_search = RandomizedSearchCV(
                    config['model'], config['params'], 
                    n_iter=50, cv=5, scoring='f1', n_jobs=-1, 
                    verbose=0, random_state=42
                )
                random_search.fit(self.X_train, self.y_train)
                best_model = random_search.best_estimator_
                print(f"      Najbolji parametri: {random_search.best_params_}")
                print(f"      Najbolji CV score: {random_search.best_score_:.4f}")
            else:
                best_model = config['model']
                best_model.fit(self.X_train, self.y_train)
            
            self.models[name] = best_model
            
            # Evaluacija
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
            
            # Metrike
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            # Cross-validation
            cv_scores = cross_val_score(best_model, self.X_train, self.y_train, cv=5, scoring='f1')
            
            # Feature importance (za tree-based modele)
            if hasattr(best_model, 'feature_importances_'):
                self.feature_importance[name] = best_model.feature_importances_
            
            self.results[name] = {
                'model': best_model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }
            
            print(f"      ✅ F1: {f1:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}")
        
        # Treniranje ensemble modela
        self.train_ensemble_models()
        
        print("✅ Svi modeli istrenirani!")
    
    def train_ensemble_models(self):
        """Trenira ensemble modele"""
        print("   🔧 Treniranje ensemble modela...")
        
        # Voting Classifier
        voting_clf = VotingClassifier(
            estimators=[
                ('rf', self.models['Random Forest']),
                ('gb', self.models['Gradient Boosting']),
                ('et', self.models['Extra Trees'])
            ],
            voting='soft'
        )
        voting_clf.fit(self.X_train, self.y_train)
        
        # Evaluacija
        y_pred = voting_clf.predict(self.X_test)
        y_pred_proba = voting_clf.predict_proba(self.X_test)[:, 1]
        
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        
        cv_scores = cross_val_score(voting_clf, self.X_train, self.y_train, cv=5, scoring='f1')
        
        self.models['Voting Ensemble'] = voting_clf
        self.results['Voting Ensemble'] = {
            'model': voting_clf,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred)
        }
        
        print(f"      ✅ Voting Ensemble - F1: {f1:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}")
    
    def generate_comprehensive_report(self):
        """Generira sveobuhvatan izvještaj"""
        print("\n📊 Generiranje sveobuhvatnog izvještaja...")
        
        # 1. Tablica rezultata
        self.create_results_table()
        
        # 2. Confusion matrix za sve modele
        self.create_confusion_matrices()
        
        # 3. ROC krivulje
        self.create_roc_curves()
        
        # 4. Precision-Recall krivulje
        self.create_precision_recall_curves()
        
        # 5. Feature importance (za tree-based modele)
        self.create_feature_importance()
        
        # 6. Model comparison
        self.create_model_comparison()
        
        # 7. Cross-validation rezultati
        self.create_cv_results()
        
        # 8. Learning curves
        self.create_learning_curves()
        
        # 9. Detaljni izvještaj
        self.create_detailed_report()
        
        # 10. Spremi modele
        self.save_models()
        
        print("✅ Sveobuhvatan izvještaj generiran!")
    
    def create_results_table(self):
        """Kreira tablicu rezultata"""
        print("   📊 Kreiranje tablice rezultata...")
        
        results_data = []
        for name, result in self.results.items():
            results_data.append({
                'Model': name,
                'Accuracy': f"{result['accuracy']:.4f}",
                'Precision': f"{result['precision']:.4f}",
                'Recall': f"{result['recall']:.4f}",
                'F1-Score': f"{result['f1']:.4f}",
                'CV Mean': f"{result['cv_mean']:.4f}",
                'CV Std': f"{result['cv_std']:.4f}"
            })
        
        df_results = pd.DataFrame(results_data)
        df_results = df_results.sort_values('F1-Score', ascending=False)
        
        # Spremi kao CSV
        os.makedirs('ml_system/results', exist_ok=True)
        df_results.to_csv('ml_system/results/rezultati_modela.csv', index=False)
        
        # Prikaži tablicu
        print("\n" + "="*80)
        print("REZULTATI TRENIRANIH MODELA")
        print("="*80)
        print(df_results.to_string(index=False))
        print("="*80)
    
    def create_confusion_matrices(self):
        """Kreira confusion matrice za sve modele"""
        print("   📊 Kreiranje confusion matrica...")
        
        n_models = len(self.results)
        cols = 3
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (name, result) in enumerate(self.results.items()):
            row = idx // cols
            col = idx % cols
            
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Benigni', 'Maligni'],
                       yticklabels=['Benigni', 'Maligni'],
                       ax=axes[row, col])
            axes[row, col].set_title(f'{name}\nConfusion Matrix')
            axes[row, col].set_xlabel('Predviđeno')
            axes[row, col].set_ylabel('Stvarno')
        
        # Sakrij prazne subplotove
        for idx in range(n_models, rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        os.makedirs('ml_system/visualizations', exist_ok=True)
        plt.savefig('ml_system/visualizations/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_roc_curves(self):
        """Kreira ROC krivulje za sve modele"""
        print("   📊 Kreiranje ROC krivulja...")
        
        plt.figure(figsize=(12, 8))
        
        for name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
                auc_score = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Krivulje - Svi Modeli')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.savefig('ml_system/visualizations/roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_precision_recall_curves(self):
        """Kreira Precision-Recall krivulje za sve modele"""
        print("   📊 Kreiranje Precision-Recall krivulja...")
        
        plt.figure(figsize=(12, 8))
        
        for name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                precision, recall, _ = precision_recall_curve(self.y_test, result['y_pred_proba'])
                auc_score = auc(recall, precision)
                plt.plot(recall, precision, label=f'{name} (AUC = {auc_score:.3f})', linewidth=2)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Krivulje - Svi Modeli')
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        
        plt.savefig('ml_system/visualizations/precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_feature_importance(self):
        """Kreira feature importance grafove"""
        print("   📊 Kreiranje feature importance grafova...")
        
        tree_models = ['Random Forest', 'Gradient Boosting', 'Extra Trees', 'Decision Tree']
        
        for name in tree_models:
            if name in self.feature_importance:
                plt.figure(figsize=(10, 6))
                
                # Sortiraj značajke po važnosti
                indices = np.argsort(self.feature_importance[name])[::-1]
                top_features = indices[:20]  # Top 20 značajki
                
                plt.bar(range(len(top_features)), 
                       self.feature_importance[name][top_features])
                plt.xlabel('Značajke')
                plt.ylabel('Važnost')
                plt.title(f'Top 20 Feature Importance - {name}')
                plt.xticks(range(len(top_features)), 
                          [f'F{i}' for i in top_features], rotation=45)
                plt.tight_layout()
                
                plt.savefig(f'ml_system/visualizations/feature_importance_{name.lower().replace(" ", "_")}.png', 
                           dpi=300, bbox_inches='tight')
                plt.show()
    
    def create_model_comparison(self):
        """Kreira usporedbu modela"""
        print("   📊 Kreiranje usporedbe modela...")
        
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for idx, metric in enumerate(metrics):
            values = [self.results[name][metric] for name in self.results.keys()]
            names = list(self.results.keys())
            
            bars = axes[idx].bar(range(len(names)), values)
            axes[idx].set_title(f'{metric.title()} Comparison')
            axes[idx].set_xlabel('Modeli')
            axes[idx].set_ylabel(metric.title())
            axes[idx].set_xticks(range(len(names)))
            axes[idx].set_xticklabels(names, rotation=45, ha='right')
            
            # Dodaj vrijednosti na bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                             f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('ml_system/visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_cv_results(self):
        """Kreira cross-validation rezultate"""
        print("   📊 Kreiranje cross-validation rezultata...")
        
        names = list(self.results.keys())
        cv_means = [self.results[name]['cv_mean'] for name in names]
        cv_stds = [self.results[name]['cv_std'] for name in names]
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(range(len(names)), cv_means, yerr=cv_stds, 
                      capsize=5, alpha=0.7)
        
        plt.xlabel('Modeli')
        plt.ylabel('F1-Score (CV)')
        plt.title('Cross-Validation Rezultati - Svi Modeli')
        plt.xticks(range(len(names)), names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # Dodaj vrijednosti na bars
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                     f'{mean:.3f}±{std:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('ml_system/visualizations/cv_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_learning_curves(self):
        """Kreira learning curves za najbolje modele"""
        print("   📊 Kreiranje learning curves...")
        
        # Odaberi top 3 modele po F1 score
        sorted_models = sorted(self.results.items(), key=lambda x: x[1]['f1'], reverse=True)
        top_models = sorted_models[:3]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, (name, result) in enumerate(top_models):
            train_sizes, train_scores, val_scores = learning_curve(
                result['model'], self.X_train, self.y_train,
                cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10),
                scoring='f1'
            )
            
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            axes[idx].plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
            axes[idx].fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
            axes[idx].plot(train_sizes, val_mean, 'o-', color='g', label='Cross-validation score')
            axes[idx].fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='g')
            
            axes[idx].set_xlabel('Training Examples')
            axes[idx].set_ylabel('F1 Score')
            axes[idx].set_title(f'Learning Curve - {name}')
            axes[idx].legend(loc='best')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ml_system/visualizations/learning_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_detailed_report(self):
        """Kreira detaljni tekstualni izvještaj"""
        print("   📊 Kreiranje detaljnog izvještaja...")
        
        report = []
        report.append("="*80)
        report.append("DETALJNI IZVJEŠTAJ - ML ANALIZA")
        report.append("="*80)
        report.append("")
        
        # Sortiraj modele po F1 score
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['f1'], reverse=True)
        
        report.append("RANGIRANJE MODELA PO F1 SCORE:")
        report.append("-" * 40)
        for i, (name, result) in enumerate(sorted_results, 1):
            report.append(f"{i}. {name}: F1={result['f1']:.4f}, Accuracy={result['accuracy']:.4f}, "
                        f"Precision={result['precision']:.4f}")
        report.append("")
        
        # Najbolji model
        best_model_name, best_result = sorted_results[0]
        report.append(f"NAJBOLJI MODEL: {best_model_name}")
        report.append("-" * 40)
        report.append(f"F1 Score: {best_result['f1']:.4f}")
        report.append(f"Accuracy: {best_result['accuracy']:.4f}")
        report.append(f"Precision: {best_result['precision']:.4f}")
        report.append(f"Recall: {best_result['recall']:.4f}")
        report.append(f"Cross-Validation: {best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")
        report.append("")
        
        # Detaljna analiza svakog modela
        report.append("DETALJNA ANALIZA SVIH MODELA:")
        report.append("=" * 80)
        
        for name, result in sorted_results:
            report.append(f"\n{name.upper()}")
            report.append("-" * len(name))
            report.append(f"Accuracy: {result['accuracy']:.4f}")
            report.append(f"Precision: {result['precision']:.4f}")
            report.append(f"Recall: {result['recall']:.4f}")
            report.append(f"F1-Score: {result['f1']:.4f}")
            report.append(f"Cross-Validation: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}")
            
            # Confusion matrix
            cm = result['confusion_matrix']
            report.append(f"Confusion Matrix:")
            report.append(f"  TN: {cm[0,0]}, FP: {cm[0,1]}")
            report.append(f"  FN: {cm[1,0]}, TP: {cm[1,1]}")
        
        # Spremi izvještaj
        os.makedirs('ml_system/results', exist_ok=True)
        with open('ml_system/results/detaljni_izvjestaj.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        # Prikaži izvještaj
        print('\n'.join(report))
    
    def save_models(self):
        """Sprema sve trenirane modele"""
        print("   💾 Spremanje modela...")
        
        # Spremi sve modele
        for name, model in self.models.items():
            filename = f"{self.models_path}/{name.lower().replace(' ', '_')}.joblib"
            joblib.dump(model, filename)
            print(f"      ✅ {name} spremljen kao {filename}")
        
        # Spremi scaler
        joblib.dump(self.scalers['robust'], f'{self.models_path}/robust_scaler.joblib')
        print("      ✅ RobustScaler spremljen")
        
        # Spremi feature selection info
        if 'anova' in self.feature_selectors:
            joblib.dump(self.feature_selectors['anova'], f'{self.models_path}/feature_selector.joblib')
            print("      ✅ Feature selector spremljen")
        
        # Spremi metapodatke
        metadata = {
            'training_date': datetime.now().isoformat(),
            'n_features': self.X_train.shape[1],
            'n_samples_train': self.X_train.shape[0],
            'n_samples_test': self.X_test.shape[0],
            'best_model': max(self.results.items(), key=lambda x: x[1]['f1'])[0],
            'model_performance': {name: {
                'accuracy': result['accuracy'],
                'precision': result['precision'],
                'recall': result['recall'],
                'f1': result['f1']
            } for name, result in self.results.items()}
        }
        
        with open(f'{self.models_path}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print("      ✅ Metapodaci spremljeni")
        
        print("      ✅ Svi modeli spremljeni!")
    
    def predict_single_image(self, image_path):
        """Predviđa klasu za jednu sliku"""
        try:
            # Učitaj sliku
            img = cv2.imread(image_path)
            if img is None:
                return None, "Greška pri učitavanju slike"
            
            # Preprocesiraj sliku
            img = cv2.resize(img, (224, 224))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            
            # Ekstraktiraj značajke
            features = self.extract_advanced_features(img)
            features = features.reshape(1, -1)
            
            # Primijeni feature selection
            if 'anova' in self.feature_selectors:
                features = self.feature_selectors['anova'].transform(features)
            
            # Primijeni skaliranje
            features = self.scalers['robust'].transform(features)
            
            # Predviđi s najboljim modelom
            best_model_name = max(self.results.items(), key=lambda x: x[1]['f1'])[0]
            best_model = self.models[best_model_name]
            
            prediction = best_model.predict(features)[0]
            probability = best_model.predict_proba(features)[0]
            
            result = {
                'prediction': 'benign' if prediction == 0 else 'malignant',
                'confidence': float(max(probability)),
                'model_used': best_model_name,
                'probabilities': {
                    'benign': float(probability[0]),
                    'malignant': float(probability[1])
                }
            }
            
            return result, None
            
        except Exception as e:
            return None, str(e)

def main():
    """Glavna funkcija"""
    print("🚀 DermaScan AI - ML Engine")
    print("="*50)
    
    # Kreiraj ML engine
    engine = DermaScanMLEngine()
    
    # Učitaj i preprocesiraj podatke
    if not engine.load_and_preprocess_data():
        print("❌ Greška pri učitavanju podataka!")
        return
    
    # Treniraj modele
    engine.train_models()
    
    # Generiraj izvještaj
    engine.generate_comprehensive_report()
    
    print("\n🎉 ML analiza završena!")
    print("📁 Rezultati su spremljeni u folder 'ml_system/'")

if __name__ == "__main__":
    main()
