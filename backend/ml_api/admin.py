from django.contrib import admin
from .models import MoleAnalysis

@admin.register(MoleAnalysis)
class MoleAnalysisAdmin(admin.ModelAdmin):
    list_display = ('id', 'result', 'confidence', 'model_used', 'uploaded_at', 'analysis_time')
    list_filter = ('result', 'model_used', 'uploaded_at')
    search_fields = ('id', 'result', 'model_used')
    readonly_fields = ('id', 'uploaded_at')
    
    fieldsets = (
        ('Osnovne informacije', {
            'fields': ('id', 'image', 'result', 'confidence')
        }),
        ('Tehnički detalji', {
            'fields': ('model_used', 'analysis_time', 'uploaded_at')
        }),
    )
