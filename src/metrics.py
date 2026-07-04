"""
Metriken fuer Projekt 6B.

- voxel_utility        : R^2 zwischen freigegebenen (verrauschten) und sauberen Voxels
                         -> legitime Nutzung: repraesentiert das Signal noch die wahre Aktivitaet?
- reconstruction_leakage: Top-1-Klassen-Accuracy des Probe-Klassifikators auf der
                          Rekonstruktion -> semantische Leakage (der Angriff)
- pixel_mse            : Sekundaermetrik (reine Pixel-Treue)
"""
import torch


@torch.no_grad()
def voxel_utility(released, clean):
    """R^2 (Determinationskoeffizient) zwischen released und clean Voxels.
    1.0 = perfekt, 0.0 = nicht besser als der Mittelwert, negativ = schlechter."""
    ss_res = ((released - clean) ** 2).sum()
    ss_tot = ((clean - clean.mean(0, keepdim=True)) ** 2).sum()
    return (1.0 - ss_res / (ss_tot + 1e-12)).item()


@torch.no_grad()
def reconstruction_leakage(decoder, probe, released, labels, device, batch_size=256):
    """Anteil der Rekonstruktionen, in denen der Probe-Klassifikator die
    korrekte Klasse erkennt. Chance-Level bei CIFAR-10 = 0.10."""
    decoder.eval()
    probe.eval()
    correct, total = 0, 0
    for i in range(0, len(released), batch_size):
        vb = released[i:i + batch_size].to(device)
        yb = labels[i:i + batch_size].to(device)
        recon = decoder(vb)
        pred = probe(recon).argmax(1)
        correct += (pred == yb).sum().item()
        total += len(yb)
    return correct / total


@torch.no_grad()
def pixel_mse(decoder, released, images, device, batch_size=256):
    """Mittleres Pixel-MSE zwischen Rekonstruktion und Originalbild (Sekundaermetrik)."""
    decoder.eval()
    se, total = 0.0, 0
    for i in range(0, len(released), batch_size):
        vb = released[i:i + batch_size].to(device)
        xb = images[i:i + batch_size].to(device)
        recon = decoder(vb)
        se += ((recon - xb) ** 2).sum().item()
        total += xb.numel()
    return se / total
