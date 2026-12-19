# Create your views here.
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .serializers import ECGPredictionSerializer

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "ecg_random_forest.pkl"

model = joblib.load(MODEL_PATH)

class ECGPredictionView(APIView):

    def post(self, request):

        serializer = ECGPredictionSerializer(data=request.data)

        if serializer.is_valid():

            validated_data = cast(dict[str, Any], serializer.validated_data)
            ecg_samples = validated_data["ecg_samples"]

            ecg_array = np.array(ecg_samples, dtype=np.float32)

            mean = np.mean(ecg_array)
            std = np.std(ecg_array)

            if std < 1e-8:
                return Response(
                    {"error": "Invalid ECG signal: standard deviation is zero."},
                    status=status.HTTP_400_BAD_REQUEST
                )

            ecg_array = (ecg_array - mean) / std

            ecg_array = ecg_array.reshape(1, 216)

            prediction = model.predict(ecg_array)

            predicted_class = prediction[0]

            class_names = {
                "N": "Normal",
                "A": "Atrial Premature Beat",
                "V": "Premature Ventricular Contraction"
            }

            return Response({
                "prediction": str(predicted_class),
                "class_name": class_names.get(
                    str(predicted_class),
                    "Unknown"
                )
            })

        return Response(
            serializer.errors,
            status=status.HTTP_400_BAD_REQUEST
        )