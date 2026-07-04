"""
Einstiegspunkt fuer Projekt 6B (Version A).

Ablauf:
  Schritt 1  saubere Voxels via ResNet-Generator erzeugen        (data_generation)
  Schritt 2  Encoder (Bild -> Voxel) trainieren
  (Probe)    unabhaengigen Klassifikator auf CIFAR trainieren    (nur Messung)
  Schritt 3  Baseline-Decoder (Voxel -> Bild) ohne Rauschen
  Schritt 4  sigma-Sweep: Rauschen an der Encoder-Output-Schnittstelle,
             pro sigma  Utility (R^2) und Leakage (Klassen-Accuracy) messen
  Auswertung Tradeoff-Kurve plotten, results.csv schreiben, Steigungen vergleichen

Ausfuehren:
  pip install torch torchvision numpy matplotlib
  python train.py
"""
import os
import csv
import copy

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (DEVICE, OUT_DIR, BATCH_SIZE, ENC_EPOCHS, DEC_EPOCHS,
                    PROBE_EPOCHS, LR, SIGMAS, RETRAIN_DECODER_PER_SIGMA,
                    SAVE_RECON_FOR, SEED, SSIM_WEIGHT, QUICK_SIGMA0_ONLY,
                    USE_CACHE, CKPT_CACHE_DIR, N_TRAIN, N_TEST, VOXEL_DIM, PROJECTION, STOP_AFTER_ENCODER,
                    ADV_ALPHA, ADV_N_ITER, ADV_PROBE_WEIGHT)
from data_generation import generate_clean_voxels, set_seed
from models import Encoder, AttackDecoder, ProbeClassifier, LatentPerturbationNet
from metrics import voxel_utility, reconstruction_leakage, pixel_mse
from ssim import ssim_loss


# ----------------------------------------------------------------------------
# Generische Trainings-Helfer (arbeiten auf In-Memory-Tensoren, kein DataLoader)
# ----------------------------------------------------------------------------
def _iterate(n, bs, shuffle=True):
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train_regressor(model, X, Y, epochs, lr=LR, name="model"):
    """MSE-Regression  X -> Y  (fuer den Encoder: Bild->Voxel)."""
    model.to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        running = 0.0
        for b in _iterate(len(X), BATCH_SIZE):
            xb, yb = X[b].to(DEVICE), Y[b].to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(b)
        if (ep + 1) % max(1, epochs // 3) == 0:
            print(f"  [{name}] Epoch {ep+1}/{epochs}  MSE={running/len(X):.4f}")
    return model


def train_decoder(model, V, X, epochs, lr=LR, ssim_weight=SSIM_WEIGHT, name="decoder"):
    """Decoder-Training  Voxel V -> Bild X  mit kombiniertem Loss:
        Loss = ssim_weight * (1 - SSIM) + (1 - ssim_weight) * MSE
    MSE haelt Farb-/Helligkeitstreue, SSIM erzwingt Struktur/Schaerfe.
    SSIM statt Perceptual -> keine Zirkularitaet mit der Leakage-Metrik."""
    model.to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse_fn = nn.MSELoss()
    for ep in range(epochs):
        run_mse, run_ssim = 0.0, 0.0
        for b in _iterate(len(V), BATCH_SIZE):
            vb, xb = V[b].to(DEVICE), X[b].to(DEVICE)
            opt.zero_grad()
            recon = model(vb)
            l_mse = mse_fn(recon, xb)
            l_ssim = ssim_loss(recon, xb)
            loss = ssim_weight * l_ssim + (1.0 - ssim_weight) * l_mse
            loss.backward()
            opt.step()
            run_mse += l_mse.item() * len(b)
            run_ssim += l_ssim.item() * len(b)
        if (ep + 1) % max(1, epochs // 3) == 0:
            print(f"  [{name}] Epoch {ep+1}/{epochs}  "
                  f"MSE={run_mse/len(V):.4f}  (1-SSIM)={run_ssim/len(V):.4f}")
    return model


def train_classifier(model, X, Y, epochs, lr=LR, name="probe"):
    """Cross-Entropy-Klassifikation  X -> Y  (fuer den Probe-Klassifikator)."""
    model.to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        running, correct = 0.0, 0
        for b in _iterate(len(X), BATCH_SIZE):
            xb, yb = X[b].to(DEVICE), Y[b].to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(b)
            correct += (logits.argmax(1) == yb).sum().item()
        if (ep + 1) % max(1, epochs // 3) == 0:
            print(f"  [{name}] Epoch {ep+1}/{epochs}  acc={correct/len(X):.3f}")
    return model


@torch.no_grad()
def encoder_output(encoder, X):
    """Encoder-Vorhersage (predizierte Voxels) fuer alle Eingaben X (Features)."""
    encoder.eval()
    outs = []
    for i in range(0, len(X), BATCH_SIZE):
        outs.append(encoder(X[i:i + BATCH_SIZE].to(DEVICE)).cpu())
    return torch.cat(outs)


@torch.no_grad()
def regressor_mse(model, X, Y):
    """Mittleres MSE eines Regressors auf (X, Y) — fuer Train/Test-Diagnose."""
    model.eval()
    se, n = 0.0, 0
    for i in range(0, len(X), BATCH_SIZE):
        xb, yb = X[i:i + BATCH_SIZE].to(DEVICE), Y[i:i + BATCH_SIZE].to(DEVICE)
        se += ((model(xb) - yb) ** 2).sum().item()
        n += yb.numel()
    return se / n


def _ckpt_path(name):
    """Cache-Dateiname haengt von den Daten-Parametern ab (N_TRAIN/N_TEST/
    VOXEL_DIM/PROJECTION/SEED), damit ein Wechsel dieser Werte nie versehentlich
    ein zu altes Encoder-/Probe-Checkpoint laedt."""
    os.makedirs(CKPT_CACHE_DIR, exist_ok=True)
    tag = f"n{N_TRAIN}_{N_TEST}_v{VOXEL_DIM}_{PROJECTION}_seed{SEED}"
    return os.path.join(CKPT_CACHE_DIR, f"{name}_{tag}.pt")


def load_or_train(model, path, train_fn, *train_args, **train_kwargs):
    """Laedt model.state_dict() von path falls vorhanden (und USE_CACHE=True),
    sonst trainiert via train_fn(model, *train_args, **train_kwargs) und speichert
    danach. train_fn muss das (trainierte) model-Objekt zurueckgeben."""
    if USE_CACHE and os.path.exists(path):
        print(f"  [Cache] Lade Gewichte: {path}")
        model.to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        print("###### is returned")
        return model
    model = train_fn(model, *train_args, **train_kwargs)
    if USE_CACHE:
        torch.save(model.state_dict(), path)
        print(f"  [Cache] Gewichte gespeichert: {path}")
    return model



def add_noise(voxels, sigma, seed=None):
    """Differential-Privacy-artiges Rauschen an der Uebergabe-Schnittstelle.
    sigma ist relativ zur Signal-std (Voxels sind standardisiert -> std ~ 1)."""
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(voxels.shape, generator=g)
    else:
        noise = torch.randn_like(voxels)
    return voxels + sigma * noise


def add_perturbed_noise(z, x, decoder, epsilon, alpha=ADV_ALPHA, n_iter=ADV_N_ITER,
                        probe=None, labels=None, probe_weight=ADV_PROBE_WEIGHT):
    if epsilon == 0:
        return z

    perturb_net = LatentPerturbationNet(alpha=alpha, n_iter=n_iter,
                                        probe_weight=probe_weight)
    perturb_net.to(DEVICE)

    released = []
    for b in _iterate(len(z), BATCH_SIZE, shuffle=False):
        zb = z[b].to(DEVICE)
        xb = x[b].to(DEVICE)
        yb = labels[b].to(DEVICE) if labels is not None else None
        released.append(
            perturb_net(zb, xb, decoder, epsilon, probe=probe, labels=yb).cpu()
        )

    return torch.cat(released)



# ----------------------------------------------------------------------------
# Beispielrekonstruktionen speichern
# ----------------------------------------------------------------------------
def save_reconstructions(decoder, released_test, images_test, sigma, n=8):
    print("in save reconstructions")
    decoder.eval()
    with torch.no_grad():
        recon = decoder(released_test[:n].to(DEVICE)).cpu()
    fig, axes = plt.subplots(2, n, figsize=(1.4 * n, 3))
    for j in range(n):
        axes[0, j].imshow(images_test[j].permute(1, 2, 0).numpy())
        axes[0, j].axis("off")
        axes[1, j].imshow(recon[j].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[1, j].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=9)
    axes[1, 0].set_ylabel("Rekonstr.", fontsize=9)
    fig.suptitle(f"sigma = {sigma}", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"reconstructions_sigma_{sigma}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Hauptprogramm
# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    print(f"Device: {DEVICE}")

    # --- Schritt 1: saubere Voxels (ResNet-Generator, kein Rauschen) ---
    print("\n[Schritt 1] Synthetische Gehirndaten erzeugen ...")
    Xtr, Ytr, Xte, Yte, Vtr, Vte, EncFtr, EncFte = generate_clean_voxels()
    print(f"  Train: {len(Xtr)}  Test: {len(Xte)}  Voxel-Dim: {Vtr.shape[1]}")

    # --- Schritt 2: Encoder (ResNet-34-Features -> Voxel) ---
    print("\n[Schritt 2] Encoder trainieren (Features -> Voxel) ...")
    encoder = load_or_train(
        Encoder(feature_dim=EncFtr.shape[1]), _ckpt_path("encoder"),
        train_regressor, EncFtr, Vtr, ENC_EPOCHS, name="Encoder")
    # Train/Test-MSE: Diagnose Underfitting (beide hoch) vs Overfitting (Train<<Test)
    enc_mse_tr = regressor_mse(encoder, EncFtr, Vtr)
    enc_mse_te = regressor_mse(encoder, EncFte, Vte)
    print(f"  [Encoder] MSE  train={enc_mse_tr:.4f}  test={enc_mse_te:.4f}  "
          f"(Voxel-Varianz ~1.0; <<1 = lernt etwas, ~1 = Underfitting? )")
    
    # --- Breakpoint: nur Encoder evaluieren, Rest ueberspringen ---
    if STOP_AFTER_ENCODER:
        print("\n[STOP] STOP_AFTER_ENCODER=True — Pipeline hier angehalten.")
        print(f"  Train R² ≈ {1 - enc_mse_tr:.3f}")
        print(f"  Test  R² ≈ {1 - enc_mse_te:.3f}")
        print("  Wenn zufriedenstellend: STOP_AFTER_ENCODER=False setzen und vollen Sweep starten.")
        return

    # --- Probe-Klassifikator (nur Messung) ---
    print("\n[Probe] Klassifikator auf echtem CIFAR trainieren (nur Messung) ...")
    probe = load_or_train(
        ProbeClassifier(), _ckpt_path("probe"),
        train_classifier, Xtr, Ytr, PROBE_EPOCHS, name="Probe")

    # Encoder-Ausgaben (predizierte Voxels) einmal berechnen — aus den Features
    enc_tr = encoder_output(encoder, EncFtr)
    enc_te = encoder_output(encoder, EncFte)

    # --- Schneller Vorabtest: nur sigma=0 (Bildqualitaet pruefen, kein Sweep) ---
    if QUICK_SIGMA0_ONLY:
        print("\n[QUICK] Nur sigma=0 — Vorabtest der Rekonstruktionsqualitaet ...")
        decoder = train_decoder(AttackDecoder(), enc_tr, Xtr, DEC_EPOCHS, name="Decoder(s=0)")
        utility = voxel_utility(enc_te, Vte)
        leakage = reconstruction_leakage(decoder, probe, enc_te, Yte, DEVICE)
        mse = pixel_mse(decoder, enc_te, Xte, DEVICE)
        print(f"  sigma=0  Utility(R2)={utility:+.3f}  "
              f"Leakage(acc)={leakage:.3f}  PixelMSE={mse:.4f}")
        save_reconstructions(decoder, enc_te, Xte, 0.0)
        print(f"\nBeispielbilder: {os.path.join(OUT_DIR, 'reconstructions_sigma_0.0.png')}")
        print("Wenn die Rekonstruktion erkennbar ist: QUICK_SIGMA0_ONLY=False setzen "
              "und vollen Sweep rechnen.")
        return

    # --- Schritt 3: Baseline-Decoder trainieren (fuer sigma=0 und als Referenz fuer Perturbationen) ---
    baseline_decoder = None
    # if not RETRAIN_DECODER_PER_SIGMA:
    print("\n[Schritt 3] Baseline-Decoder trainieren (Voxel -> Bild, sigma=0) ...")
    baseline_decoder = load_or_train(
        AttackDecoder(), _ckpt_path("decoder_baseline"),
        train_decoder, enc_tr, Xtr, DEC_EPOCHS, name="Decoder(base)")

    # --- Schritt 4: sigma-Sweep ---
    print("\n[Schritt 4] sigma-Sweep mit adversarischer Perturbation ...")
    rows = []
    for sigma in SIGMAS:
        print(f"### sigma = {sigma} ###")
        # Adversarische Perturbation an der Encoder-Output-Schnittstelle
        # (Baseline-Decoder als Referenz fuer die Perturbations-Optimierung)
        rel_tr = add_perturbed_noise(enc_tr, Xtr, baseline_decoder, epsilon=sigma, 
                                      alpha=ADV_ALPHA, n_iter=ADV_N_ITER,
                                      probe=probe, labels=Ytr)
        rel_te = add_perturbed_noise(enc_te, Xte, baseline_decoder, epsilon=sigma,
                                      alpha=ADV_ALPHA, n_iter=ADV_N_ITER,
                                      probe=probe, labels=Yte)

        # Decoder: staerkster Angreifer trainiert gegen das jeweilige Stoersignal
        if RETRAIN_DECODER_PER_SIGMA:
            decoder = load_or_train(
                AttackDecoder(), _ckpt_path(f"decoder_sigma{sigma}"),
                train_decoder, rel_tr, Xtr, DEC_EPOCHS, name=f"Decoder(s={sigma})")
        else:
            decoder = baseline_decoder

        # Metriken (auf Test):
        #   Utility  = R^2(released, SAUBERE Ziel-Voxels)  -> legitime Nutzung
        #   Leakage  = Klassen-Accuracy auf der Rekonstruktion -> Angriff
        utility = voxel_utility(rel_te, Vte)
        leakage = reconstruction_leakage(decoder, probe, rel_te, Yte, DEVICE)
        mse = pixel_mse(decoder, rel_te, Xte, DEVICE)

        print(f"  sigma={sigma:>4}  Utility(R2)={utility:+.3f}  "
              f"Leakage(acc)={leakage:.3f}  PixelMSE={mse:.4f}")
        rows.append({"sigma": sigma, "utility_r2": utility,
                     "leakage_acc": leakage, "pixel_mse": mse})

        if sigma in SAVE_RECON_FOR:
            save_reconstructions(decoder, rel_te, Xte, sigma)

    # --- Ergebnisse speichern ---
    csv_path = os.path.join(OUT_DIR, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sigma", "utility_r2",
                                               "leakage_acc", "pixel_mse"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nErgebnisse: {csv_path}")

    plot_tradeoff(rows)
    interpret(rows)


# ----------------------------------------------------------------------------
# Auswertung
# ----------------------------------------------------------------------------
def plot_tradeoff(rows):
    sig = [r["sigma"] for r in rows]
    util = [r["utility_r2"] for r in rows]
    leak = [r["leakage_acc"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.set_xlabel("sigma  (Rauschen, relativ zur Signal-std)")
    ax1.set_ylabel("Utility  —  R²(released, clean voxels)", color="tab:blue")
    ax1.plot(sig, util, "o-", color="tab:blue", label="Utility (legitime Nutzung)")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Leakage  —  Klassen-Accuracy auf Rekonstruktion", color="tab:red")
    ax2.plot(sig, leak, "s--", color="tab:red", label="Leakage (Angriff)")
    ax2.axhline(0.10, color="gray", ls=":", lw=1)  # CIFAR-10 Chance-Level
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("Privacy-Utility-Tradeoff:  faellt Leakage schneller als Utility?")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "tradeoff_curve.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Plot:       {path}")


def interpret(rows):
    """Normiert beide Kurven auf ihren sigma=0-Wert und vergleicht den relativen Abfall."""
    base = rows[0]
    u0, l0 = base["utility_r2"], base["leakage_acc"]
    print("\n--- Interpretation (relativer Abfall ggue. sigma=0) ---")
    print(f"{'sigma':>6} {'Utility%':>10} {'Leakage%':>10}   Befund")
    for r in rows:
        # relativer Erhalt: 1.0 = unveraendert, 0.0 = vollstaendig eingebrochen
        u_keep = (r["utility_r2"] / u0) if u0 != 0 else float("nan")
        l_keep = (r["leakage_acc"] / l0) if l0 != 0 else float("nan")
        flag = ""
        if r["sigma"] > 0 and l_keep < u_keep - 0.05:
            flag = "Leakage faellt schneller -> echter Schutz"
        elif r["sigma"] > 0 and abs(l_keep - u_keep) <= 0.05:
            flag = "parallel -> nur Qualitaetsverlust"
        print(f"{r['sigma']:>6} {u_keep*100:>9.1f}% {l_keep*100:>9.1f}%   {flag}")
    print("\nLesart: Wenn ueber den sigma-Bereich die Leakage-Spalte deutlich "
          "schneller faellt\nals die Utility-Spalte, schuetzt das Rauschen echt. "
          "Fallen beide parallel,\nist es nur Qualitaetsverlust und die "
          "Governance-Empfehlung laeuft (so) leer.")


if __name__ == "__main__":
    main()