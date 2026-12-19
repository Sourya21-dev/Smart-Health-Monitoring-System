from django.urls import path
from .views import ECGPredictionView

urlpatterns = [
    path("predict/", ECGPredictionView.as_view(), name="ecg-predict"),
    ]