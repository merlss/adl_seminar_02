"""
Modelle fuer Projekt 6B.

- Encoder         : Bild -> Voxel   (das untersuchte Brain-Encoding-Modell, Version A)
- AttackDecoder   : Voxel -> Bild   (der Inversion-Risk / "Angriff") — KEINE Skip-Connections
- ProbeClassifier : Bild -> Klasse  (nur Mess-Instrument fuer semantische Leakage)
"""
import torch
import torch.nn as nn

from config import VOXEL_DIM


class Encoder(nn.Module):
    """Encoder-Input-Features (ResNet-34, FEATURE_DIM) -> Voxels (VOXEL_DIM).

    Version A, korrigiert: Der Encoder operiert auf vorberechneten Stimulus-Features
    eines ANDEREN Netzes als der Voxel-Generator (ResNet-18). Damit ist die
    Bild->Voxel-Abbildung lernbar (kein Underfitting), ohne direkten
    Informationsdurchgriff vom Generator. Ein MLP genuegt fuer Feature->Voxel.
    """
    def __init__(self, feature_dim=512, voxel_dim=VOXEL_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, voxel_dim),
        )

    def forward(self, x):
        return self.net(x)


class AttackDecoder(nn.Module):
    """Voxels (VOXEL_DIM) -> rekonstruiertes Bild (3x32x32) in [0,1].

    Ein einziger Bottleneck, KEINE Skip-Connections: so kann das injizierte
    Rauschen nicht umgangen werden und die sigma-Metrik bleibt interpretierbar.
    """
    def __init__(self, voxel_dim=VOXEL_DIM):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(voxel_dim, 128 * 4 * 4), nn.ReLU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),  # 8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),   # 16
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),                     # 32, [0,1]
        )

    def forward(self, v):
        x = self.fc(v).view(-1, 128, 4, 4)
        return self.deconv(x)


class ProbeClassifier(nn.Module):
    """Unabhaengiger CIFAR-Klassifikator, ausschliesslich zur Leakage-Messung.

    Wird auf echtem CIFAR trainiert und dann auf Rekonstruktionen angewendet:
    'Steckt im rekonstruierten Bild noch die richtige Klasse?'
    Bewusst NICHT der ResNet-Generator (Zirkularitaet vermeiden).
    """
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class LatentPerturbationNet(nn.Module):
    def __init__(self, alpha=0.1, n_iter=5, probe_weight=1.0):
        super().__init__()
        self.alpha = alpha
        self.n_iter = n_iter
        self.probe_weight = probe_weight
        self.mse_fn = nn.MSELoss()
        self.ce_fn = nn.CrossEntropyLoss()

    def forward(self, z, x, decoder, epsilon, probe=None, labels=None):
        if epsilon == 0:
            return z

        decoder.eval()
        if probe is not None:
            probe.eval()

        z_adv = z.clone()
        for _ in range(self.n_iter):
            z_adv.requires_grad_(True)
            x_recon = decoder(z_adv)
            adv_loss = self.mse_fn(x_recon, x)
            if probe is not None and labels is not None:
                loss_probe = self.ce_fn(probe(x_recon), labels.to(z_adv.device))
                adv_loss = adv_loss - self.probe_weight * loss_probe

            grads = torch.autograd.grad(adv_loss, z_adv, create_graph=False)[0]
            z_adv = z_adv.detach() + self.alpha * torch.sign(grads)
            delta = torch.clamp(z_adv - z, -epsilon, epsilon)
            z_adv = z + delta

        return z_adv.detach()
