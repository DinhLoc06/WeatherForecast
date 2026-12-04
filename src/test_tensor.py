
import torch
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("===== DEVICE =====")
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("\n===== TENSOR CHECK =====")

for name in ["X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"]:
    tensor = torch.load(DATA_DIR / f"{name}.pt", map_location="cpu", weights_only=True)

    print(f"{name}:")
    print("  Shape:", tuple(tensor.shape))
    print("  Dtype:", tensor.dtype)
    print("  Finite:", torch.isfinite(tensor).all().item())

print("\n===== GPU TEST =====")

if device.type == "cuda":
    test_tensor = torch.randn(2521, 30, 8, device=device)
    print("GPU calculation:", (test_tensor @ test_tensor.transpose(1, 2)).shape)
    print("VRAM allocated:", round(torch.cuda.memory_allocated() / 1024**3, 3), "GB")

print("\nTensor check completed!")
