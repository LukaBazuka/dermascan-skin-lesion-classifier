from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='home'),  # Glavna stranica
    path('analyze/', views.analyze_mole, name='analyze_mole'),
    path('analysis/<str:analysis_id>/', views.get_analysis_detail, name='get_analysis'),
    path('analyses/', views.get_analysis_history, name='get_all_analyses'),
    path('models/', views.get_available_models, name='get_available_models'),
    path('analyze/selected-model/', views.analyze_with_selected_model, name='analyze_with_selected_model'),
    path('analyze/all-models/', views.analyze_with_all_models, name='analyze_with_all_models'),
    path('analysis/<str:analysis_id>/delete/', views.delete_analysis, name='delete_analysis'),
    path('statistics/', views.get_statistics, name='get_statistics'),
    path('ml-system-info/', views.get_ml_system_info, name='get_ml_system_info'),
]
