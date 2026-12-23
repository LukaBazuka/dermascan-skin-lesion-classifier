import os
import uuid
import time
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.conf import settings
import json
from .models import MoleAnalysis
from .serializers import MoleAnalysisSerializer
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import sys
import os
from django.db import models

# Dodaj ml_system u Python path - koristi apsolutnu putanju
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ml_system_path = os.path.join(project_root, 'ml_system')
sys.path.append(ml_system_path)

try:
    from ml_predictor import predict_mole, get_ml_predictor
    ML_SYSTEM_AVAILABLE = True
except ImportError as e:
    print(f"ML sustav nije dostupan: {e}")
    ML_SYSTEM_AVAILABLE = False

def index(request):
    """Glavna stranica aplikacije"""
    return render(request, 'ml_api/index.html')

@api_view(['POST'])
@csrf_exempt
def analyze_mole(request):
    """Analizira madež koristeći napredni ML sustav"""
    try:
        if 'image' not in request.FILES:
            return Response({
                'error': 'Nije pronađena slika'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        image_file = request.FILES['image']
        
        # Generiraj jedinstveno ime datoteke
        file_extension = os.path.splitext(image_file.name)[1]
        filename = f"{uuid.uuid4()}{file_extension}"
        
        # Spremi sliku
        file_path = default_storage.save(f'moles/{filename}', image_file)
        full_path = os.path.join(settings.MEDIA_ROOT, file_path)
        
        start_time = time.time()
        
        # Koristi napredni ML sustav ako je dostupan
        if ML_SYSTEM_AVAILABLE:
            # Predviđi koristeći napredni ML sustav s najboljim modelom
            prediction_result = predict_mole(full_path)
            
            if 'error' in prediction_result:
                return Response({
                    'error': prediction_result['error']
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            
            # Kreiraj analizu - confidence je već u postocima
            analysis = MoleAnalysis.objects.create(
                image=file_path,
                result=prediction_result['prediction'],
                confidence=prediction_result['confidence'],  # Već je u postocima (0-100)
                model_used=prediction_result.get('model_used', 'Advanced ML System'),
                analysis_time=time.time() - start_time
            )
            
            # Dohvati performanse modela koji je korišten
            model_performance = None
            try:
                predictor = get_ml_predictor()
                if predictor:
                    model_performance = predictor.get_model_performance(analysis.model_used)
            except:
                pass
            
            # Dodaj dodatne informacije
            response_data = {
                'id': str(analysis.id),
                'result': analysis.result,
                'confidence': analysis.confidence,
                'model_used': analysis.model_used,
                'analysis_time': analysis.analysis_time,
                'image_url': request.build_absolute_uri(analysis.image.url),
                'probabilities': prediction_result.get('probabilities', {}),
                'timestamp': prediction_result.get('timestamp', ''),
                'ml_system': 'Advanced ML System',
                'model_performance': model_performance
            }
            
        else:
            # Fallback na osnovnu analizu
            # Ovdje možete implementirati osnovnu logiku ako ML sustav nije dostupan
            analysis = MoleAnalysis.objects.create(
                image=file_path,
                result='uncertain',
                confidence=0.5,
                model_used='Basic Analysis',
                analysis_time=time.time() - start_time
            )
            
            response_data = {
                'id': str(analysis.id),
                'result': analysis.result,
                'confidence': analysis.confidence,
                'model_used': analysis.model_used,
                'analysis_time': analysis.analysis_time,
                'image_url': request.build_absolute_uri(analysis.image.url),
                'ml_system': 'Basic Analysis (ML system not available)'
            }
        
        return Response(response_data, status=status.HTTP_201_CREATED)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri analizi: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
def get_analysis_history(request):
    """Vraća povijest analiza"""
    try:
        analyses = MoleAnalysis.objects.all().order_by('-uploaded_at')
        serializer = MoleAnalysisSerializer(analyses, many=True)
        
        # Dodaj informacije o ML sustavu
        response_data = {
            'analyses': serializer.data,
            'ml_system_available': ML_SYSTEM_AVAILABLE,
            'total_analyses': len(analyses)
        }
        
        if ML_SYSTEM_AVAILABLE:
            try:
                predictor = get_ml_predictor()
                if predictor:
                    best_model_info = predictor.get_best_model_info()
                    response_data['best_model'] = best_model_info
            except:
                pass
        
        return Response(response_data, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri dohvaćanju povijesti: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
def get_analysis_detail(request, analysis_id):
    """Vraća detalje specifične analize"""
    try:
        analysis = MoleAnalysis.objects.get(id=analysis_id)
        serializer = MoleAnalysisSerializer(analysis)
        
        response_data = serializer.data
        response_data['image_url'] = request.build_absolute_uri(analysis.image.url)
        
        return Response(response_data, status=status.HTTP_200_OK)
        
    except MoleAnalysis.DoesNotExist:
        return Response({
            'error': 'Analiza nije pronađena'
        }, status=status.HTTP_404_NOT_FOUND)
    except Exception as e:
        return Response({
            'error': f'Greška pri dohvaćanju analize: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
def get_ml_system_info(request):
    """Vraća informacije o ML sustavu"""
    try:
        info = {
            'ml_system_available': ML_SYSTEM_AVAILABLE,
            'system_name': 'DermaScan AI Advanced ML System',
            'features': [
                'Osnovna ekstrakcija značajki (RGB, HSV, gradijenti, histogram)',
                'Standard skaliranje',
                'GridSearchCV za hiperparametre',
                'Cross-validation (5-fold)',
                'Ensemble metode',
                'Automatski odabir najboljeg modela'
            ],
            'models': [
                'Random Forest',
                'Gradient Boosting',
                'Extra Trees',
                'Decision Tree',
                'SVM',
                'Logistic Regression',
                'K-Nearest Neighbors',
                'Naive Bayes',
                'Voting Ensemble'
            ]
        }
        
        if ML_SYSTEM_AVAILABLE:
            try:
                predictor = get_ml_predictor()
                if predictor:
                    best_model_info = predictor.get_best_model_info()
                    model_performance = predictor.get_model_performance()
                    
                    info['best_model'] = best_model_info
                    info['model_performance'] = model_performance
                    info['loaded_models'] = list(predictor.models.keys())
            except Exception as e:
                info['error'] = f'Greška pri dohvaćanju informacija: {str(e)}'
        
        return Response(info, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri dohvaćanju informacija: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['POST'])
def analyze_with_all_models(request):
    """Analizira madež sa svim modelima i vraća usporedbu"""
    if not ML_SYSTEM_AVAILABLE:
        return Response({
            'error': 'ML sustav nije dostupan'
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
    
    try:
        if 'image' not in request.FILES:
            return Response({
                'error': 'Nije pronađena slika'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        image_file = request.FILES['image']
        
        # Generiraj jedinstveno ime datoteke
        file_extension = os.path.splitext(image_file.name)[1]
        filename = f"{uuid.uuid4()}{file_extension}"
        
        # Spremi sliku
        file_path = default_storage.save(f'moles/{filename}', image_file)
        full_path = os.path.join(settings.MEDIA_ROOT, file_path)
        
        # Predviđi sa svim modelima
        predictor = get_ml_predictor()
        if not predictor:
            return Response({
                'error': 'ML predictor nije dostupan'
            }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        
        result, error = predictor.predict_with_all_models(full_path)
        
        if error:
            return Response({
                'error': error
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        
        # Dodaj URL slike
        result['image_url'] = request.build_absolute_uri(f'/media/{file_path}')
        
        return Response(result, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri analizi: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['DELETE'])
def delete_analysis(request, analysis_id):
    """Briše specifičnu analizu"""
    try:
        analysis = MoleAnalysis.objects.get(id=analysis_id)
        
        # Obriši sliku ako postoji
        if analysis.image:
            if os.path.exists(analysis.image.path):
                os.remove(analysis.image.path)
        
        analysis.delete()
        
        return Response({
            'message': 'Analiza uspješno obrisana'
        }, status=status.HTTP_200_OK)
        
    except MoleAnalysis.DoesNotExist:
        return Response({
            'error': 'Analiza nije pronađena'
        }, status=status.HTTP_404_NOT_FOUND)
    except Exception as e:
        return Response({
            'error': f'Greška pri brisanju: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
def get_statistics(request):
    """Vraća statistike analiza"""
    try:
        total_analyses = MoleAnalysis.objects.count()
        benign_count = MoleAnalysis.objects.filter(result='benign').count()
        malignant_count = MoleAnalysis.objects.filter(result='malignant').count()
        uncertain_count = MoleAnalysis.objects.filter(result='uncertain').count()
        
        # Prosječna confidence
        avg_confidence = MoleAnalysis.objects.aggregate(
            avg_confidence=models.Avg('confidence')
        )['avg_confidence'] or 0
        
        # Prosječno vrijeme analize
        avg_time = MoleAnalysis.objects.aggregate(
            avg_time=models.Avg('analysis_time')
        )['avg_time'] or 0
        
        stats = {
            'total_analyses': total_analyses,
            'benign_count': benign_count,
            'malignant_count': malignant_count,
            'uncertain_count': uncertain_count,
            'avg_confidence': round(avg_confidence, 3),
            'avg_analysis_time': round(avg_time, 3),
            'ml_system_available': ML_SYSTEM_AVAILABLE
        }
        
        return Response(stats, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri dohvaćanju statistika: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
def get_available_models(request):
    """Vraća listu dostupnih ML modela"""
    try:
        if not ML_SYSTEM_AVAILABLE:
            return Response({
                'error': 'ML sustav nije dostupan'
            }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        
        predictor = get_ml_predictor()
        if not predictor:
            return Response({
                'error': 'ML predictor nije dostupan'
            }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        
        # Dohvati informacije o modelima
        models_info = []
        model_performance = predictor.get_model_performance()
        
        for model_name in predictor.models.keys():
            model_info = {
                'name': model_name,
                'available': True,
                'is_ensemble': 'Ensemble' in model_name,
                'is_best': model_name == predictor.best_model_name
            }
            
            # Dodaj performanse ako su dostupne
            if model_performance and model_name in model_performance:
                model_info['performance'] = model_performance[model_name]
            
            models_info.append(model_info)
        
        response_data = {
            'models': models_info,
            'best_model': predictor.best_model_name,
            'total_models': len(models_info),
            'ml_system_available': True
        }
        
        return Response(response_data, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri dohvaćanju modela: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['POST'])
def analyze_with_selected_model(request):
    """Analizira madež s odabranim modelom"""
    if not ML_SYSTEM_AVAILABLE:
        return Response({
            'error': 'ML sustav nije dostupan'
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
    
    try:
        if 'image' not in request.FILES:
            return Response({
                'error': 'Nije pronađena slika'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Dohvati odabrani model iz request body-a
        selected_model = request.data.get('model', 'Voting Ensemble')
        
        image_file = request.FILES['image']
        
        # Generiraj jedinstveno ime datoteke
        file_extension = os.path.splitext(image_file.name)[1]
        filename = f"{uuid.uuid4()}{file_extension}"
        
        # Spremi sliku
        file_path = default_storage.save(f'moles/{filename}', image_file)
        full_path = os.path.join(settings.MEDIA_ROOT, file_path)
        
        start_time = time.time()
        
        # Predviđi s odabranim modelom
        predictor = get_ml_predictor()
        if not predictor:
            return Response({
                'error': 'ML predictor nije dostupan'
            }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        
        # Provjeri da li odabrani model postoji
        if selected_model not in predictor.models:
            return Response({
                'error': f'Model "{selected_model}" nije dostupan'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Predviđi s odabranim modelom
        result, error = predictor.predict_single_image(full_path, use_ensemble=False, selected_model=selected_model)
        
        if error:
            return Response({
                'error': error
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        
        # Kreiraj analizu - confidence je već u postocima
        analysis = MoleAnalysis.objects.create(
            image=file_path,
            result=result['prediction'],
            confidence=result['confidence'],  # Već je u postocima (0-100)
            model_used=selected_model,
            analysis_time=time.time() - start_time
        )
        
        # Dohvati performanse odabranog modela
        model_performance = None
        try:
            model_performance = predictor.get_model_performance(selected_model)
        except:
            pass
        
        # Dodaj dodatne informacije
        response_data = {
            'id': str(analysis.id),
            'result': analysis.result,
            'confidence': analysis.confidence,
            'model_used': selected_model,
            'analysis_time': analysis.analysis_time,
            'image_url': request.build_absolute_uri(analysis.image.url),
            'probabilities': result.get('probabilities', {}),
            'timestamp': result.get('timestamp', ''),
            'ml_system': 'Advanced ML System',
            'model_performance': model_performance
        }
        
        return Response(response_data, status=status.HTTP_201_CREATED)
        
    except Exception as e:
        return Response({
            'error': f'Greška pri analizi: {str(e)}'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
