import onnxruntime as ort
import os, ctypes
from pathlib import Path

os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")
os.add_dll_directory(r"C:\Program Files\NVIDIA\CUDNN\v9.0\bin\12.3")
print("onnxruntime:", ort.__version__)
print("providers:", ort.get_available_providers())


print("PATH snippet:", ";".join(os.environ["PATH"].split(";")[:6]), "...")
for dll in [
    "cudnn_ops_infer64_8.dll",
    "cudnn_cnn_infer64_8.dll",
    "cudnn64_9.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
]:
    try:
        ctypes.CDLL(dll)
        print(dll, "OK")
    except OSError as e:
        print(dll, "missing ->", e)

providers_cuda = Path(ort.__file__).resolve().parent / "capi" / "onnxruntime_providers_cuda.dll"
print("onnxruntime_providers_cuda.dll path:", providers_cuda)
if not providers_cuda.exists():
    print("onnxruntime_providers_cuda.dll missing from expected location")
else:
    try:
        ctypes.CDLL(str(providers_cuda))
        print("onnxruntime_providers_cuda.dll loaded successfully")
    except OSError as e:
        print("onnxruntime_providers_cuda.dll failed to load ->", e)
