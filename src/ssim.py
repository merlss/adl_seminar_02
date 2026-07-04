"""
Differenzierbarer SSIM (Structural Similarity) in reinem PyTorch.

Bewusst SSIM und NICHT ein Perceptual-Loss: SSIM misst strukturelle
Bildaehnlichkeit (Helligkeit, Kontrast, Struktur) rein bildbasiert, ohne ein
Klassifikator-Backbone. Damit wird der Decoder auf Schaerfe/Struktur optimiert,
aber NICHT auf "klassifizierbar aussehen" — das vermeidet Zirkularitaet mit der
Probe-basierten Leakage-Metrik.

Verwendung:
    loss = ssim_loss(recon, target)     # = 1 - mean SSIM, in [0, 2], 0 = identisch
"""
import torch
import torch.nn.functional as F


def _gaussian_window(window_size=11, sigma=1.5, channels=3, device="cpu"):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window_2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)          # 1,1,W,W
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=11, sigma=1.5):
    """Mittlerer SSIM zwischen zwei Bild-Batches (B,C,H,W) in [0,1]. 1.0 = identisch."""
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, channels, img1.device)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def ssim_loss(img1, img2):
    """1 - SSIM, als Verlust (0 = perfekt strukturgleich)."""
    return 1.0 - ssim(img1, img2)
