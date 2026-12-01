"""check_setup.py - verifica spatiul liber, instalarea PyTorch si recunoasterea GPU-ului."""
import shutil

free_gb = shutil.disk_usage(".").free / 1024 ** 3
print(f"Spatiu liber pe disc: {free_gb:.1f} GB  ->", "OK" if free_gb >= 8 else "PREA PUTIN (cerinta: minim 8 GB)")

try:
    import torch
    import torchvision
except ImportError as e:
    raise SystemExit(f"Lipseste un pachet: {e}. Instaleaza torch si torchvision (vezi pytorch.org).")

print("torch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("CUDA disponibil:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("  GPU:", torch.cuda.get_device_name(0))
    print("  versiune CUDA folosita de PyTorch:", torch.version.cuda)
print("MPS (Apple) disponibil:", torch.backends.mps.is_available())

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
x = torch.randn(1000, 1000, device=device)
print(f"Test inmultire de matrici pe '{device}':", (x @ x).shape, "-> merge")

