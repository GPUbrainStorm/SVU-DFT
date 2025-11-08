from django.db import models

# video class to store uploaded videos results
class Video(models.Model):

    name = models.CharField(max_length=255)
    analyzed_at = models.DateTimeField(auto_now_add=True)
    result = models.CharField(max_length=64)

    class Meta:
        ordering = ["-analyzed_at"]

    def __str__(self) -> str:
        return f"{self.name} ({self.result})"

# class to store full analysis results
class AnalysisResult(models.Model):

    video = models.OneToOneField(Video, on_delete=models.CASCADE, related_name="analysis")
    payload = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Analytics for {self.video.name}"