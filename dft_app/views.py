import json
import base64
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView
from django.shortcuts import render, redirect
from django.conf import settings
from django.http import JsonResponse, HttpResponseBadRequest, HttpResponseNotFound
from django.views.decorators.csrf import csrf_exempt
from django.utils.crypto import get_random_string
from pathlib import Path
from django.db.models import Count
from ml.inference import serve
from .models import Video, AnalysisResult


# Simple login view that keeps the dashboard locked to one account
class SingleUserLoginView(LoginView):

    template_name = "dft_app/login.html"

    def form_valid(self, form):
        allowed_username = settings.ALLOWED_SITE_USERNAME
        username = form.cleaned_data.get("username")
        if allowed_username and username != allowed_username:
            form.add_error(None, "This account is not permitted to access the dashboard.")
            return self.form_invalid(form)
        return super().form_valid(form)


@login_required
def home(request):
    # Serve the main upload page for authenticated users
    return render(request, "dft_app/upload.html")


@login_required
def heatmap(request):
    # Provide metadata about the training heatmap so the UI can fetch previews
    rel_img = Path("reports") / "training_heatmap.png"
    rel_json = Path("reports") / "training_heatmap.json"
    image_path = Path(settings.MEDIA_ROOT) / rel_img
    json_path = Path(settings.MEDIA_ROOT) / rel_json

    exists = image_path.exists()
    json_exists = json_path.exists()
    timestamp = int(image_path.stat().st_mtime) if exists else None
    json_timestamp = int(json_path.stat().st_mtime) if json_exists else None

    image_url = f"{settings.MEDIA_URL}{rel_img.as_posix()}" if exists else None
    image_data = None
    if exists:
        try:
            data_bytes = image_path.read_bytes()
            import base64
            image_data = "data:image/png;base64," + base64.b64encode(data_bytes).decode("ascii")
        except Exception:
            image_data = None
    interactive_payload = None
    if json_exists:
        try:
            interactive_payload = json.loads(json_path.read_text())
        except Exception:
            interactive_payload = None

    interactive_available = interactive_payload is not None
    interactive_url = (
        f"{settings.MEDIA_URL}{rel_json.as_posix()}"
        if json_exists and interactive_available
        else None
    )
    if not interactive_available:
        json_timestamp = None

    if request.GET.get("mode") != "json":
        return redirect("home")

    video_stats = {
        (row["result"] or "unknown"): row["total"]
        for row in Video.objects.values("result").annotate(total=Count("id"))
    }

    return JsonResponse({
        "exists": exists,
        "image_url": image_url,
        "image_data": image_data,
        "timestamp": timestamp,
        "interactive_available": interactive_available,
        "interactive_url": interactive_url,
        "interactive_timestamp": json_timestamp,
        "interactive_payload": interactive_payload,
        "video_stats": video_stats,
    })

# Make sure the inference model is loaded only once per process
_LOADED = False
def _ensure_model_loaded(preferred_device: str | None = None):
    global _LOADED
    if not _LOADED:
        serve.load(settings.MODEL_DIR, device=preferred_device)
        _LOADED = True

# Main endpoint that accepts uploads, runs inference, and returns JSON
@login_required
@csrf_exempt
def upload_and_analyze(request):
    if request.method != "POST":
        return HttpResponseBadRequest("POST a 'file' (video).")
    if "file" not in request.FILES:
        return HttpResponseBadRequest("No file uploaded under key 'file'.")
    if request.POST.get("terms") != "on":
        return JsonResponse(
            {"error": "You must accept the terms and conditions before analysis."},
            status=400,
        )

    # Save the uploaded file
    vid = request.FILES["file"]
    job_id = get_random_string(12)
    user_dir = Path(settings.MEDIA_ROOT) / "uploads" / job_id
    user_dir.mkdir(parents=True, exist_ok=True)
    video_path = user_dir / vid.name

    with open(video_path, "wb") as f:
        for chunk in vid.chunks():
            f.write(chunk)

    # Run the analysis process (prefer GPU, fall back to CPU)
    _ensure_model_loaded(preferred_device="cuda")
    try:
        result = serve.predict(video_path, device="cuda")
    except Exception:
        result = serve.predict(video_path, device="cpu")

    # Save result JSON for reference and later improvements
    (user_dir / "result.json").write_text(json_dumps(result))

    # Persist summary in the database
    video_obj = Video.objects.create(
        name=vid.name,
        result=result.get("label_balanced") or result.get("label_strict") or "unknown",
    )
    AnalysisResult.objects.create(video=video_obj, payload=result)

    return JsonResponse({
        "job_id": job_id,
        "video": str(video_path),
        "result": result
    })

# Serialize JSON quickly, using ujson when available
def json_dumps(obj) -> str:
    try:
        import ujson as json
    except Exception:
        import json
    return json.dumps(obj, ensure_ascii=False, indent=2)

# Redirect unknown URLs based on whether the user is logged in
def not_found_redirect(request, exception):
    """Redirect 404s to login or home depending on session state."""
    media_url = settings.MEDIA_URL or "/media/"
    static_url = settings.STATIC_URL or "/static/"
    if request.path.startswith(media_url) or request.path.startswith(static_url):
        return HttpResponseNotFound()
    if request.user.is_authenticated:
        return redirect("home")
    return redirect(settings.LOGIN_URL)