"""
SCHRITT 1 — Synthetische Gehirndaten erzeugen.

ResNet-18 (eingefroren) ist NUR der Datengenerator, nicht Teil des untersuchten
Systems. Es bildet CIFAR-Bilder auf 512-dim Features ab; eine feste
Zufallsprojektion bricht diese auf VOXEL_DIM "Voxels" herunter. KEIN Rauschen
in diesem Schritt — die so erzeugten Voxels sind die saubere Ground Truth.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torchvision.models import (resnet18, ResNet18_Weights,
                                resnet34, ResNet34_Weights)

from config import (DEVICE, SEED, N_TRAIN, N_TEST, RESNET_INPUT_SIZE,
                    BATCH_SIZE, FEATURE_DIM, VOXEL_DIM, PROJECTION,
                    USE_CACHE, DATA_CACHE_DIR)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _synthetic_data_cache_path():
    """Cache-Datei haengt von allen Parametern ab, die die erzeugten Daten
    beeinflussen -> bei Aenderung von N_TRAIN/N_TEST/VOXEL_DIM/PROJECTION wird
    automatisch ein neuer Cache verwendet statt eines veralteten."""
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    name = f"synthetic_data_n{N_TRAIN}_{N_TEST}_v{VOXEL_DIM}_{PROJECTION}_seed{SEED}.pt"
    return os.path.join(DATA_CACHE_DIR, name)


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _subset_tensors(dataset, n):
    """Wandelt die ersten n Beispiele in (Bilder, Labels)-Tensoren um.
    Bilder: n x 3 x 32 x 32 in [0, 1]."""
    n = min(n, len(dataset))
    xs, ys = [], []
    for i in range(n):
        x, y = dataset[i]          # x: 3x32x32 in [0,1] dank ToTensor
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.tensor(ys)


def load_cifar(n_train=N_TRAIN, n_test=N_TEST, root="../data"):
    tf = T.ToTensor()
    train = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tf)
    test = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tf)
    Xtr, Ytr = _subset_tensors(train, n_train)
    Xte, Yte = _subset_tensors(test, n_test)
    return Xtr, Ytr, Xte, Yte


def build_resnet_extractor():
    """GENERATOR-Netz: vortrainiertes ResNet-18 ohne Klassifikationskopf -> 512-dim.
    Erzeugt die Ziel-Voxels. Eingefroren, eval-Modus."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=weights)
    net.fc = nn.Identity()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(DEVICE)


def build_encoder_feature_extractor():
    """ENCODER-Input-Netz: vortrainiertes ResNet-34 ohne Klassifikationskopf -> 512-dim.
    BEWUSST ein ANDERES Netz als der Generator (ResNet-18), um direkten
    Informationsdurchgriff (Zirkularitaet) zu vermeiden. Eine ImageNet-bedingte
    Rest-Korrelation der Feature-Raeume bleibt bestehen (Limitation). Eingefroren."""
    weights = ResNet34_Weights.IMAGENET1K_V1
    net = resnet34(weights=weights)
    net.fc = nn.Identity()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(DEVICE)


def _preprocess_for_resnet(x):
    """x: B x 3 x 32 x 32 in [0,1]  ->  hochskaliert + ImageNet-normalisiert."""
    x = F.interpolate(x, size=RESNET_INPUT_SIZE, mode="bilinear", align_corners=False)
    x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
    return x


@torch.no_grad()
def extract_features(net, X):
    """X: N x 3 x 32 x 32 in [0,1]  ->  N x FEATURE_DIM."""
    feats = []
    for i in range(0, len(X), BATCH_SIZE):
        xb = X[i:i + BATCH_SIZE].to(DEVICE)
        feats.append(net(_preprocess_for_resnet(xb)).cpu())
    return torch.cat(feats)


def make_random_projection(feature_dim=FEATURE_DIM, voxel_dim=VOXEL_DIM, seed=SEED):
    """Feste Zufallsprojektion 512 -> VOXEL_DIM (nicht informationsoptimiert)."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(feature_dim, voxel_dim, generator=g) / (feature_dim ** 0.5)
    return W


def make_pca_projection(features, voxel_dim=VOXEL_DIM):
    """Informationsoptimale Projektion: die VOXEL_DIM varianzreichsten Richtungen
    der (zentrierten) Trainings-Features. Rueckgabe:
        W            : feature_dim x voxel_dim Projektionsmatrix
        feat_mean    : Zentrierungsvektor (muss vor der Projektion abgezogen werden)
        explained    : Anteil der Gesamtvarianz, der von VOXEL_DIM Komponenten erklaert wird
    """
    feat_mean = features.mean(0, keepdim=True)
    Xc = features - feat_mean
    # SVD der zentrierten Daten: Spalten von V sind die Hauptrichtungen
    # (torch.linalg.svd ist numerisch stabil; full_matrices=False fuer Effizienz)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    W = Vh[:voxel_dim].t()                       # feature_dim x voxel_dim
    var = S ** 2
    explained = (var[:voxel_dim].sum() / var.sum()).item()
    return W, feat_mean, explained


def generate_clean_voxels():
    """Komplette Schritt-1-Pipeline.

    Rueckgabe:
        Xtr, Xte       : Stimulus-Bilder (Decoder-Ziel), [0,1]
        Ytr, Yte       : Klassenlabels (nur fuer Probe + Leakage-Metrik)
        Vtr, Vte       : SAUBERE Ziel-Voxels (standardisiert) — die Ground Truth
        EncFtr, EncFte : ResNet-34-Features als Encoder-INPUT (standardisiert)

    Bei USE_CACHE=True wird zuerst ein passender Cache in DATA_CACHE_DIR gesucht
    (Dateiname kodiert N_TRAIN/N_TEST/VOXEL_DIM/PROJECTION/SEED). Treffer -> direkt
    geladen, kein erneuter ResNet-Forward-Pass. Sonst -> wie bisher berechnet und
    anschliessend fuer den naechsten Lauf gespeichert.
    """
    cache_path = _synthetic_data_cache_path()
    if USE_CACHE and os.path.exists(cache_path):
        print(f"  [Cache] Lade synthetische Daten aus {cache_path} ...")
        d = torch.load(cache_path)
        return (d["Xtr"], d["Ytr"], d["Xte"], d["Yte"],
                d["Vtr"], d["Vte"], d["EncFtr"], d["EncFte"])

    set_seed()
    Xtr, Ytr, Xte, Yte = load_cifar()

    # --- Generator: ResNet-18 -> Ziel-Voxels ---
    net = build_resnet_extractor()
    Ftr = extract_features(net, Xtr)
    Fte = extract_features(net, Xte)

    # --- Encoder-Input: ResNet-34-Features (ANDERES Netz, gegen Zirkularitaet) ---
    enc_net = build_encoder_feature_extractor()
    EncFtr = extract_features(enc_net, Xtr)
    EncFte = extract_features(enc_net, Xte)
    # Encoder-Features standardisieren (stabileres Training)
    ef_mu = EncFtr.mean(0, keepdim=True)
    ef_sd = EncFtr.std(0, keepdim=True) + 1e-6
    EncFtr = (EncFtr - ef_mu) / ef_sd
    EncFte = (EncFte - ef_mu) / ef_sd

    # --- Projektion 512 -> VOXEL_DIM (umschaltbar) ---
    if PROJECTION == "pca":
        W, feat_mean, explained = make_pca_projection(Ftr, VOXEL_DIM)
        Vtr = (Ftr - feat_mean) @ W
        Vte = (Fte - feat_mean) @ W
        print(f"  Projektion: PCA  ({VOXEL_DIM} Komponenten erklaeren "
            f"{explained*100:.1f}% der Feature-Varianz)")
    elif PROJECTION == "random":
        W = make_random_projection(FEATURE_DIM, VOXEL_DIM)
        Vtr = Ftr @ W
        Vte = Fte @ W
        print(f"  Projektion: random ({VOXEL_DIM} Dim, nicht informationsoptimiert)")
    elif PROJECTION == "none":
        Vtr = Ftr
        Vte = Fte
        print(f"  Projektion: keine ({VOXEL_DIM} Dim, volle ResNet-18 Features)")
    else:
        raise ValueError(f"Unbekannte PROJECTION: {PROJECTION!r}")

    # Standardisieren mit Trainings-Statistik -> Voxel-std ~ 1, sigma interpretierbar
    mu = Vtr.mean(0, keepdim=True)
    sd = Vtr.std(0, keepdim=True) + 1e-6
    Vtr = (Vtr - mu) / sd
    Vte = (Vte - mu) / sd

    # --- Direktmessung der Voxel-Qualitaet (Obergrenze, unabhaengig von Enc/Dec) ---
    probe_acc = linear_probe_voxels(Vtr, Ytr, Vte, Yte)
    print(f"  Voxel-Qualitaet (linearer Probe direkt auf V_clean): "
          f"acc={probe_acc:.3f}  (Chance=0.10)")
    print(f"  -> Das ist die OBERGRENZE an Klasseninformation in den Voxels. "
          f"Der Angriff-Decoder\n     kann hoechstens so gut werden; "
          f"liegt die Leakage deutlich darunter, ist der Angreifer schwach.")

    if USE_CACHE:
        torch.save({"Xtr": Xtr, "Ytr": Ytr, "Xte": Xte, "Yte": Yte,
                   "Vtr": Vtr, "Vte": Vte, "EncFtr": EncFtr, "EncFte": EncFte},
                  cache_path)
        print(f"  [Cache] Synthetische Daten gespeichert: {cache_path}")

    return Xtr, Ytr, Xte, Yte, Vtr, Vte, EncFtr, EncFte


@torch.no_grad()
def _probe_eval(W, b, X, Y):
    logits = X @ W + b
    return (logits.argmax(1) == Y).float().mean().item()


def linear_probe_voxels(Vtr, Ytr, Vte, Yte, epochs=100, lr=0.05, n_classes=10):
    """Misst, wie viel Klasseninformation LINEAR direkt aus den sauberen Voxels
    lesbar ist — unabhaengig von Encoder und Decoder. Dient als Obergrenze /
    Bezugspunkt fuer die Leakage-Metrik und als belegbare Qualitaetszahl.
    Einfache logistische Regression (voll-batch, reicht bei diesen Dimensionen)."""
    d = Vtr.shape[1]
    Vtr_d, Ytr_d = Vtr.to(DEVICE), Ytr.to(DEVICE)
    W = torch.zeros(d, n_classes, device=DEVICE, requires_grad=True)
    b = torch.zeros(n_classes, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(Vtr_d @ W + b, Ytr_d)
        loss.backward()
        opt.step()
    return _probe_eval(W.detach(), b.detach(), Vte.to(DEVICE), Yte.to(DEVICE))
