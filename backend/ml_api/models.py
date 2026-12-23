from django.db import models
import uuid

class MoleAnalysis(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    image = models.ImageField(upload_to='moles/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    result = models.CharField(max_length=20, choices=[
        ('benign', 'Benigni'),
        ('malignant', 'Maligni'),
        ('uncertain', 'Neodređeno')
    ])
    confidence = models.FloatField()
    model_used = models.CharField(max_length=100)
    analysis_time = models.FloatField(help_text='Vrijeme analize u sekundama')
    
    def __str__(self):
        return f"Analiza {self.id} - {self.result} ({self.confidence:.2f}%)"
    
    class Meta:
        verbose_name_plural = "Analize madeža"
        ordering = ['-uploaded_at']
