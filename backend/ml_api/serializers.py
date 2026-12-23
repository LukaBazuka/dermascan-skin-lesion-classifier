from rest_framework import serializers
from .models import MoleAnalysis

class MoleAnalysisSerializer(serializers.ModelSerializer):
    class Meta:
        model = MoleAnalysis
        fields = '__all__'
        read_only_fields = ('id', 'uploaded_at')

class MoleAnalysisCreateSerializer(serializers.ModelSerializer):
    class Meta:
        model = MoleAnalysis
        fields = ('image', 'result', 'confidence', 'model_used', 'analysis_time')
