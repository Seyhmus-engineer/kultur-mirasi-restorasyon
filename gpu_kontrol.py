import torch
import torchvision

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("GPU kullanılabilir:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch ekran kartına erişemedi.")

print("Ekran kartı:", torch.cuda.get_device_name(0))

# GPU üzerinde küçük bir görüntü işleme ve öğrenme denemesi
model = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).cuda()
goruntu = torch.randn(1, 3, 64, 64, device="cuda")

sonuc = model(goruntu)
sonuc.square().mean().backward()
torch.cuda.synchronize()

print("GPU_TEST_TAMAM")