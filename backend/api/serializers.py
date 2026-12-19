from rest_framework import serializers
class ECGPredictionSerializer(serializers.Serializer):

    ecg_samples = serializers.ListField(
        child=serializers.FloatField(),
        min_length=216,
        max_length=216,
    )