from django.urls import path
from django.contrib.auth.views import LogoutView
from . import views

# URL patterns for dft_app
urlpatterns = [
    path("login/", views.SingleUserLoginView.as_view(), name="login"),
    path("", views.home, name="home"),
    path("upload-and-analyze", views.upload_and_analyze, name="upload_and_analyze"),
    path("heatmap", views.heatmap, name="heatmap"),
]