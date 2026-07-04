"""Zentrale Konfiguration fuer Projekt 6B (Version A)."""
import torch

# ----- Allgemein -----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
OUT_DIR = "../figures/"

# ----- Caching -----
# Vermeidet Neuberechnung von ResNet-Features/Voxels und Neutraining von
# Encoder/Probe bei jedem Lauf. Cache-Dateien haengen von N_TRAIN, N_TEST,
# VOXEL_DIM und PROJECTION ab; bei Aenderung dieser Werte automatisch neuer
# Cache-Name (siehe data_generation.py / train.py), kein manuelles Aufraeumen noetig.
USE_CACHE = True
DATA_CACHE_DIR = "../data"
CKPT_CACHE_DIR = "../checkpoints"


# ----- Daten (bewusst klein gehalten) -----
# N_TRAIN = 10000          # Teilmenge des CIFAR-Trainingssets
# N_TEST = 2000            # Teilmenge des CIFAR-Testsets
RESNET_INPUT_SIZE = 224  # CIFAR wird fuer das vortrainierte ResNet hochskaliert
BATCH_SIZE = 128

# -- Versuch 2 - Datensatz erhöhen um Encoder zu verbessern"

N_TRAIN = 40000    # war 10000, jetzt 80% des vollen CIFAR-Trainingssets
N_TEST  = 5000     # war 2000, repräsentativerer Testset

STOP_AFTER_ENCODER = False   # auf False setzen wenn Encoder gut genug

# ----- Voxel-Raum (synthetische "Gehirndaten") -----
FEATURE_DIM = 512        # ResNet-18 vorletzte Schicht
#VOXEL_DIM = 256          # Dimension der synthetischen Voxels
VOXEL_DIM = 512

# Projektion 512 -> VOXEL_DIM:
#   "random" = feste Zufallsprojektion. Realistischer als fMRI-Analogie
#              (verlustbehaftet, nicht informationsoptimiert), macht den
#              Inversion-Risk tendenziell KLEINER. ABER gibt hier AUCH DEN WIDERSPRUCH, dass fMRI daten auch nicht random sind
#   "pca"    = informationsoptimale Kompression (behaelt die VOXEL_DIM
#              varianzreichsten Richtungen). worst-case fuer Privacy, macht den
#              Inversion-Risk tendenziell GROESSER. Im Paper entsprechend framen.
#PROJECTION = "pca"       # "random" oder "pca"
PROJECTION = "none"
# HINWEIS (Paper): 256 statt 100 = informationsreicheres ("grosszuegiges")
# Gehirndaten-Modell. Mehr Bildinformation ueberlebt die Kompression -> bessere
# Rekonstruktion, aber hoehere Baseline-Leakage. Das verschiebt die GESAMTE
# sigma-Kurve; der Sweep muss neu gerechnet und neu interpretiert werden.
# Als worst-case-Annahme framen ("selbst bei grosszuegiger Gehirndaten-Annahme...").

# ----- Training -----
ENC_EPOCHS = 60          # Encoder: Bild -> Voxel (mehr Epochen -> treuere Voxels)
DEC_EPOCHS = 30          # Angriff-Decoder: Voxel -> Bild
PROBE_EPOCHS = 15        # Probe-Klassifikator (nur Mess-Instrument)
LR = 1e-3

# ----- Decoder-Loss: MSE + SSIM -----
# SSIM (nicht Perceptual!) erzwingt strukturelle Schaerfe, OHNE den Decoder auf
# "klassifizierbar aussehen" zu trimmen -> vermeidet Zirkularitaet mit der
# Probe-basierten Leakage-Metrik. Loss = SSIM_WEIGHT*(1-SSIM) + (1-SSIM_WEIGHT)*MSE
SSIM_WEIGHT = 0.5

# ----- Schneller Vorabtest -----*
# Wenn True: nur sigma=0 rechnen (Encoder + 1 Decoder + Beispielbilder), KEIN
# voller Sweep. Dient nur zur Pruefung, ob die Rekonstruktion jetzt erkennbar ist.
QUICK_SIGMA0_ONLY = False

# ----- Sigma-Sweep (relativ zur Voxel-Standardabweichung) -----
# Voxels sind standardisiert (std ~ 1), daher ist sigma direkt interpretierbar:
# sigma = 0.5  ->  "halbe Signalstaerke an Rauschen".
SIGMAS = [0.5, 0.75]
# [0.0, 0.1, 0.25, 1.0, 2.0]
# [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

# Staerkster-Angreifer-Annahme: Decoder pro sigma neu trainieren.
# Auf False setzen, wenn das Rechenbudget zu knapp ist (schwaecherer Angreifer).
RETRAIN_DECODER_PER_SIGMA = True

# sigma-Werte, fuer die Beispielrekonstruktionen gespeichert werden
SAVE_RECON_FOR = [0.0, 0.5, 1.5, 3.0]

# ----- Adversarial Latent Perturbation (ARS-inspired, latent-only) -----
# Ersetze Gaussian-Rauschen durch iterative FGSM-Perturbation
# ADV_ALPHA: Schrittweite pro FGSM-Iteration (relativ zu Signal-std)
# ADV_N_ITER: Anzahl der Perturbations-Iterationen
# ADV_SSIM_WEIGHT: Gewicht für den SSIM-Anteil im adversarialen Ziel
# ADV_PROBE_WEIGHT: Gewicht für den Probe-Klassifikator-Anteil im adversarialen Ziel
ADV_ALPHA = 0.1
ADV_N_ITER = 10
ADV_SSIM_WEIGHT = 1.0
ADV_PROBE_WEIGHT = 1.0
