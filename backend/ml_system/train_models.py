#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DermaScan AI - Treniranje ML Modela
Skripta za treniranje naprednih ML modela za analizu madeža
"""

import os
import sys
import time
from datetime import datetime

def check_dependencies():
    """Provjerava dostupnost potrebnih biblioteka"""
    print("🔍 Provjera dostupnosti biblioteka...")
    
    required_packages = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('scikit-learn', 'sklearn'),
        ('opencv-python', 'cv2'),
        ('scipy', 'scipy'),
        ('joblib', 'joblib')
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"   ✅ {package_name}")
        except ImportError:
            print(f"   ❌ {package_name} - nedostaje")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n❌ Nedostaju sljedeće biblioteke: {', '.join(missing_packages)}")
        print("   Instalirajte ih pomoću: python -m pip install " + " ".join(missing_packages))
        return False
    
    print("✅ Sve potrebne biblioteke su dostupne!")
    return True

def check_data_folder():
    """Provjerava postojanje folder-a s podacima"""
    print("\n🔍 Provjera folder-a s podacima...")
    
    # Provjeri relativnu putanju (ako se pokreće iz backend/ml_system)
    data_path = "podaci"
    if not os.path.exists(data_path):
        # Pokušaj s putanjom iznad (backend)
        data_path = "../podaci"
    if not os.path.exists(data_path):
        # Pokušaj s putanjom iznad iznad (root)
        data_path = "../../podaci"
    if os.path.exists(data_path):
        print(f"   ✅ Folder 'podaci' pronađen")
        
        # Provjeri strukturu
        train_path = os.path.join(data_path, "train")
        if os.path.exists(train_path):
            benign_path = os.path.join(train_path, "benign")
            malignant_path = os.path.join(train_path, "malignant")
            
            if os.path.exists(benign_path) and os.path.exists(malignant_path):
                benign_count = len([f for f in os.listdir(benign_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                malignant_count = len([f for f in os.listdir(malignant_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                print(f"      ✅ Benigni: {benign_count} slika")
                print(f"      ✅ Maligni: {malignant_count} slika")
                print(f"      ✅ Ukupno: {benign_count + malignant_count} slika")
                return True
            else:
                print("      ❌ Nedostaju podfolderi 'benign' ili 'malignant'")
                return False
        else:
            print("      ❌ Nedostaje podfolder 'train'")
            return False
    else:
        print("   ❌ Folder 'podaci' nije pronađen!")
        print("   Kreirajte strukturu: podaci/train/benign/ i podaci/train/malignant/")
        return False

def create_folders():
    """Kreira potrebne direktorije"""
    print("\n📁 Kreiranje direktorija...")
    
    folders = [
        'models',
        'results',
        'visualizations'
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"   ✅ {folder}/")
    
    print("✅ Svi direktoriji kreirani!")

def train_models():
    """Pokreće treniranje modela"""
    print("\n🚀 Pokretanje treniranja ML modela...")
    
    try:
        # Import ML engine
        from simple_ml_engine import SimpleDermaScanMLEngine
        
        # Kreiraj engine
        engine = SimpleDermaScanMLEngine()
        
        # Učitaj i preprocesiraj podatke
        if not engine.load_and_preprocess_data():
            print("❌ Greška pri učitavanju podataka!")
            return False
        
        # Treniraj modele
        engine.train_models()
        
        # Generiraj izvještaj
        engine.generate_comprehensive_report()
        
        return True
        
    except Exception as e:
        print(f"❌ Greška pri treniranju modela: {e}")
        return False

def create_summary():
    """Kreira sažetak treniranja"""
    print("\n📊 Kreiranje sažetka...")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    summary = []
    summary.append("="*80)
    summary.append("SAŽETAK TRENIRANJA ML MODELA - DermaScan AI")
    summary.append("="*80)
    summary.append(f"Datum i vrijeme: {timestamp}")
    summary.append("")
    
    summary.append("TRENIRANI MODELI:")
    summary.append("-" * 40)
    summary.append("• Random Forest")
    summary.append("• Gradient Boosting")
    summary.append("• Extra Trees")
    summary.append("• Decision Tree")
    summary.append("• SVM")
    summary.append("• Logistic Regression")
    summary.append("• K-Nearest Neighbors")
    summary.append("• Naive Bayes")
    summary.append("• Voting Ensemble")
    summary.append("")
    
    summary.append("OSNOVNE TEHNIKE:")
    summary.append("-" * 40)
    summary.append("• Osnovna ekstrakcija značajki (RGB, HSV, gradijenti, histogram)")
    summary.append("• Standard skaliranje")
    summary.append("• GridSearchCV za hiperparametre")
    summary.append("• Cross-validation (3-fold)")
    summary.append("• Ensemble metode")
    summary.append("")
    
    summary.append("GENERIRANI REZULTATI:")
    summary.append("-" * 40)
    summary.append("• Tablica rezultata (CSV)")
    summary.append("• Confusion matrice")
    summary.append("• ROC krivulje")
    summary.append("• Precision-Recall krivulje")
    summary.append("• Feature importance grafovi")
    summary.append("• Usporedba modela")
    summary.append("• Cross-validation rezultati")
    summary.append("• Learning curves")
    summary.append("• Detaljni izvještaj")
    summary.append("• Spremljeni modeli")
    summary.append("")
    
    summary.append("INTEGRACIJA U APLIKACIJU:")
    summary.append("-" * 40)
    summary.append("• Modeli su spremljeni za korištenje u Django aplikaciji")
    summary.append("• Funkcija predict_single_image() za analizu pojedinačnih slika")
    summary.append("• Automatski odabir najboljeg modela")
    summary.append("• Vraćanje confidence score-a i vjerojatnosti")
    summary.append("")
    
    summary.append("="*80)
    
    # Spremi sažetak
    with open('ml_system/results/sazetak_treniranja.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary))
    
    # Prikaži sažetak
    print('\n'.join(summary))
    
    print("✅ Sažetak kreiran i spremljen!")

def main():
    """Glavna funkcija"""
    print("🚀 DermaScan AI - Treniranje ML Modela")
    print("="*60)
    print("Ova skripta trenira napredne ML modele za analizu madeža")
    print("="*60)
    
    start_time = time.time()
    
    # 1. Provjeri dependencies
    if not check_dependencies():
        print("\n❌ Nije moguće nastaviti bez potrebnih biblioteka!")
        return
    
    # 2. Provjeri data folder
    if not check_data_folder():
        print("\n❌ Nije moguće nastaviti bez podataka!")
        return
    
    # 3. Kreiraj direktorije
    create_folders()
    
    # 4. Treniraj modele
    success = train_models()
    
    # 5. Kreiraj sažetak
    create_summary()
    
    # 6. Finalni status
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*60)
    print("FINALNI STATUS")
    print("="*60)
    
    if success:
        print("🎉 TRENIRANJE USPJEŠNO ZAVRŠENO!")
        print(f"⏱️  Ukupno vrijeme: {duration:.2f} sekundi")
        print("📁 Rezultati su spremljeni u folder 'ml_system/'")
        print("🔍 Provjerite generirane datoteke za detaljne rezultate")
        print("🚀 Modeli su spremni za korištenje u aplikaciji!")
    else:
        print("⚠️  TRENIRANJE NIJE USPJEŠNO ZAVRŠENO!")
        print("🔍 Provjerite greške iznad za detalje")
    
    print("="*60)

if __name__ == "__main__":
    main()
