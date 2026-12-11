import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np

# Standard ImageNet normalization constants
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Predefined Fixed High-Pass & Laplacian Convolution Kernels for Residual Extraction
# 3x3 Laplacian Kernel (Single Channel)
LAPLACIAN_KERNEL_1C = torch.tensor([
    [0.0,  1.0, 0.0],
    [1.0, -4.0, 1.0],
    [0.0,  1.0, 0.0]
], dtype=torch.float32)

# 3x3 High-Pass Kernel
HIGHPASS_KERNEL_1C = torch.tensor([
    [-1.0, -1.0, -1.0],
    [-1.0,  8.0, -1.0],
    [-1.0, -1.0, -1.0]
], dtype=torch.float32)

# Expand to 3-channel depthwise convolution weights
def _build_depthwise_kernel(kernel_2d: torch.Tensor, channels: int = 3) -> torch.Tensor:
    # Shape: (out_channels, in_channels/groups, kH, kW) = (3, 1, 3, 3)
    k = kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
    return k

LAPLACIAN_WEIGHT = _build_depthwise_kernel(LAPLACIAN_KERNEL_1C, 3)
HIGHPASS_WEIGHT = _build_depthwise_kernel(HIGHPASS_KERNEL_1C, 3)


def load_image_rgb(path: str) -> Image.Image:
    """Load image from path, safely converting any mode (L, RGBA, CMYK) to RGB."""
    with Image.open(path) as img:
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img


def compute_frequency_spectrum(img_tensor_unnorm: torch.Tensor) -> torch.Tensor:
    """
    Computes the 2D Fast Fourier Transform (FFT) log-magnitude spectrum.
    
    Args:
        img_tensor_unnorm: Tensor of shape (3, H, W) or (B, 3, H, W) in range [0, 1].
    Returns:
        Frequency spectrum tensor of shape (1, H, W) or (B, 1, H, W) normalized to [0, 1].
    """
    is_batched = (img_tensor_unnorm.dim() == 4)
    if not is_batched:
        img_tensor_unnorm = img_tensor_unnorm.unsqueeze(0)

    # Convert to grayscale: Y = 0.299*R + 0.587*G + 0.114*B
    weights = torch.tensor([0.299, 0.587, 0.114], device=img_tensor_unnorm.device).view(1, 3, 1, 1)
    gray = (img_tensor_unnorm * weights).sum(dim=1, keepdim=True) # (B, 1, H, W)

    # Compute 2D FFT
    fft = torch.fft.fft2(gray)
    fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
    
    # Log magnitude spectrum: log(1 + |F|)
    magnitude = torch.abs(fft_shifted)
    log_mag = torch.log1p(magnitude)

    # Min-Max Normalization per image to [0, 1]
    b, c, h, w = log_mag.shape
    log_mag_flat = log_mag.view(b, -1)
    min_val = log_mag_flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    max_val = log_mag_flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    
    denom = max_val - min_val
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    normalized_mag = (log_mag - min_val) / denom

    if not is_batched:
        return normalized_mag.squeeze(0)
    return normalized_mag


def compute_residual_map(img_tensor_unnorm: torch.Tensor, filter_type: str = "laplacian") -> torch.Tensor:
    """
    Extracts high-frequency noise and texture residuals using fixed spatial filters.
    
    Args:
        img_tensor_unnorm: Tensor of shape (3, H, W) or (B, 3, H, W) in range [0, 1].
        filter_type: "laplacian" or "highpass"
    Returns:
        Residual tensor of shape (3, H, W) or (B, 3, H, W) normalized in range [-1, 1].
    """
    is_batched = (img_tensor_unnorm.dim() == 4)
    if not is_batched:
        img_tensor_unnorm = img_tensor_unnorm.unsqueeze(0)

    weight = LAPLACIAN_WEIGHT if filter_type == "laplacian" else HIGHPASS_WEIGHT
    weight = weight.to(img_tensor_unnorm.device, dtype=img_tensor_unnorm.dtype)

    # Depthwise convolution: groups=3 preserves color channel noise patterns
    residuals = F.conv2d(img_tensor_unnorm, weight, padding=1, groups=3)
    
    # Clip and scale to [-1, 1]
    residuals = torch.clamp(residuals, -1.0, 1.0)

    if not is_batched:
        return residuals.squeeze(0)
    return residuals


def get_base_transforms(is_train: bool = False, img_size: tuple = (224, 224)):
    """
    Builds the base transforms for the spatial and representation branches.
    Avoids aggressive compression, blur, or noise that destroys forensic artifacts.
    """
    transforms_list = [
        T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
    ]

    if is_train:
        # Subtle augmentations preserving forensic traces
        transforms_list.extend([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
            T.ColorJitter(brightness=0.1, contrast=0.1)
        ])

    transforms_list.append(T.ToTensor()) # Yields [0, 1] tensor
    return T.Compose(transforms_list)


def normalize_spatial_tensor(tensor_unnorm: torch.Tensor) -> torch.Tensor:
    """Applies standard ImageNet normalization to a [0, 1] RGB tensor."""
    mean = torch.tensor(NORM_MEAN, device=tensor_unnorm.device).view(-1, 1, 1)
    std = torch.tensor(NORM_STD, device=tensor_unnorm.device).view(-1, 1, 1)
    return (tensor_unnorm - mean) / std

