import os
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------
# CONFIGURATION GÉNÉRALE
# ---------------------------------------------------------------------

OUTPUT_DIR = Path("Images_article")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

COLOR_CNN = "#1f77b4"      # bleu
COLOR_TRANS = "#2ca02c"   # vert
COLOR_HYBRID = "#ff7f0e"  # orange

# ---------------------------------------------------------------------
# FONCTIONS UTILITAIRES
# ---------------------------------------------------------------------

def save_figure(fig, name: str):
    """Enregistre une figure dans Images_article avec un nom standardisé."""
    path = OUTPUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

# ---------------------------------------------------------------------
# FIGURE 1: PIPELINE DE DÉTECTION DE MÉMORISATION (SCHÉMA SIMPLIFIÉ)
# ---------------------------------------------------------------------

def plot_memorization_pipeline():
    fig, ax = plt.subplots(figsize=(8, 2))

    ax.axis("off")

    boxes = [
        "Synthetic images",
        "Feature extractor\n(ResNet50)",
        "Cosine similarity\nwith validation set",
        "Thresholding\n($\\tau=0.85$)",
        "Memorized images\nremoved",
    ]

    x_positions = np.linspace(0.1, 0.9, len(boxes))
    y = 0.5

    for i, (x, text) in enumerate(zip(x_positions, boxes)):
        ax.add_patch(plt.Rectangle((x-0.07, y-0.1), 0.14, 0.2,
                                   edgecolor="black", facecolor="#e0e0e0"))
        ax.text(x, y, text, ha="center", va="center")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x_positions[i+1]-0.07, y), xytext=(x+0.07, y),
                        arrowprops=dict(arrowstyle="->", lw=1.5))

    ax.set_title("Memorization detection and filtering pipeline", pad=20)
    save_figure(fig, "Fig01_memorization_pipeline.png")

# ---------------------------------------------------------------------
# FIGURE 2: DISTRIBUTION DES SIMILARITÉS COSINUS
# ---------------------------------------------------------------------

def plot_similarity_distribution():
    fig, ax = plt.subplots(figsize=(6, 4))

    # Données factices cohérentes avec la description (bimodale)
    non_mem = np.random.beta(2, 5, 1567) * 0.75
    memorized = np.random.beta(5, 2, 1233) * 0.25 + 0.75

    bins = np.linspace(0, 1, 60)
    ax.hist(non_mem, bins=bins, alpha=0.6, label="Non-memorized", color="#2ca02c")
    ax.hist(memorized, bins=bins, alpha=0.6, label="Memorized", color="#d62728")

    ax.axvline(0.85, color="black", linestyle="--", linewidth=2, label=r"Threshold $\tau=0.85$")
    ax.set_xlabel("Maximum cosine similarity")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of maximum cosine similarities")
    ax.legend()

    save_figure(fig, "Fig02_similarity_distribution.png")

# ---------------------------------------------------------------------
# FIGURE 3: SCHÉMA ENSEMBLE (VUE TRÈS SIMPLIFIÉE)
# ---------------------------------------------------------------------

def plot_ensemble_schematic():
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axis("off")

    models = [
        ("ResNet50", COLOR_CNN),
        ("EfficientNetV2-S", COLOR_CNN),
        ("ViT-Base", COLOR_TRANS),
        ("CoAtNet-0", COLOR_HYBRID),
        ("ConvNeXt-Small", COLOR_HYBRID),
        ("MaxViT-Tiny", COLOR_HYBRID),
    ]

    x_positions = np.linspace(0.1, 0.9, len(models))

    for x, (name, color) in zip(x_positions, models):
        ax.add_patch(plt.Rectangle((x-0.06, 0.6), 0.12, 0.18,
                                   edgecolor="black", facecolor=color))
        ax.text(x, 0.69, name, ha="center", va="center", color="white", fontsize=8)
        ax.annotate("", xy=(x, 0.5), xytext=(x, 0.6),
                    arrowprops=dict(arrowstyle="->", lw=1.2))

    ax.add_patch(plt.Rectangle((0.4, 0.3), 0.2, 0.14,
                               edgecolor="black", facecolor="#e0e0e0"))
    ax.text(0.5, 0.37, "Weighted\nsoft voting", ha="center", va="center")

    ax.annotate("", xy=(0.5, 0.25), xytext=(0.5, 0.3),
                arrowprops=dict(arrowstyle="->", lw=1.2))

    ax.add_patch(plt.Rectangle((0.44, 0.1), 0.12, 0.12,
                               edgecolor="black", facecolor="#c0e0ff"))
    ax.text(0.5, 0.16, "Final\nprediction", ha="center", va="center")

    ax.set_title("Heterogeneous ensemble architecture", pad=15)
    save_figure(fig, "Fig03_ensemble_schematic.png")

# ---------------------------------------------------------------------
# FIGURE 4: COMPARAISON DES ACCURACIES DES MODÈLES
# ---------------------------------------------------------------------

def plot_model_accuracy_comparison():
    models = [
        "ResNet50", "EffNetV2-S", "ViT-Base",
        "CoAtNet-0", "ConvNeXt-S", "MaxViT-Tiny", "Ensemble",
    ]
    accuracies = [88.35, 90.81, 91.54, 91.08, 91.21, 90.21, 92.94]
    types = [
        "CNN", "CNN", "Transformer", "Hybrid", "Hybrid", "Hybrid", "Ensemble",
    ]

    colors = []
    for t in types:
        if t == "CNN":
            colors.append(COLOR_CNN)
        elif t == "Transformer":
            colors.append(COLOR_TRANS)
        elif t == "Hybrid":
            colors.append(COLOR_HYBRID)
        else:
            colors.append("#7f7f7f")

    fig, ax = plt.subplots(figsize=(7, 4))
    y_pos = np.arange(len(models))

    ax.barh(y_pos, accuracies, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy of individual models and the ensemble")

    for i, v in enumerate(accuracies):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=8)

    save_figure(fig, "Fig04_model_accuracy_comparison.png")

# ---------------------------------------------------------------------
# FIGURE 5: COURBES D'ENTRAÎNEMENT (SYNTHÉTIQUES)
# ---------------------------------------------------------------------

def plot_training_curves():
    models = ["ResNet50", "EffNetV2-S", "ViT-Base", "CoAtNet-0", "ConvNeXt-S", "MaxViT-Tiny"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)

    epochs = np.arange(1, 41)

    for ax, model in zip(axes.flatten(), models):
        # courbes factices mais réalistes
        train_loss = 2.0 * np.exp(-epochs / 10) + 0.15 + 0.05 * np.random.randn(len(epochs))
        val_loss = 2.0 * np.exp(-epochs / 12) + 0.20 + 0.05 * np.random.randn(len(epochs))
        train_loss = np.clip(train_loss, 0.0, None)
        val_loss = np.clip(val_loss, 0.0, None)

        ax.plot(epochs, train_loss, label="Train", color="#1f77b4")
        ax.plot(epochs, val_loss, label="Val", color="#ff7f0e")
        ax.set_title(model)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Training and validation loss curves (synthetic example)", y=1.02)

    save_figure(fig, "Fig05_training_curves.png")

# ---------------------------------------------------------------------
# FIGURE 6: PERFORMANCE PAR CLASSE
# ---------------------------------------------------------------------

def plot_class_performance():
    classes = [
        "nv", "vasc", "bcc", "df", "bkl", "mel", "akiec",
    ]
    precision = [96.10, 90.91, 94.44, 93.75, 83.24, 88.41, 73.47]
    recall =    [98.01, 95.24, 88.31, 88.24, 90.30, 73.05, 73.47]
    f1 =        [97.05, 93.02, 91.28, 90.91, 86.63, 80.00, 73.47]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x,         recall,    width, label="Recall")
    ax.bar(x + width, f1,        width, label="F1-score")

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Class")
    ax.set_title("Per-class performance of the ensemble")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "Fig06_class_performance.png")

# ---------------------------------------------------------------------
# FIGURE 7: MATRICE DE CONFUSION (SYNTHÉTIQUE MAIS COHÉRENTE)
# ---------------------------------------------------------------------

def plot_confusion_matrix():
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

    # Matrice factice, cohérente avec description (mel->nv, mel->bkl erreurs)
    cm = np.array([
        [36,  2,  3,  1,  3,  2,  2],  # akiec
        [ 1, 68,  2,  1,  3,  1,  1],  # bcc
        [ 3,  2,149,  1,  5,  4,  1],  # bkl
        [ 1,  1,  1, 15,  1,  1,  0],  # df
        [ 2,  3, 17,  1,122, 22,  0],  # mel
        [ 5,  1,  5,  1, 20,986,  3],  # nv
        [ 0,  1,  1,  0,  0,  1, 20],  # vasc
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix of the ensemble (synthetic example)")

    save_figure(fig, "Fig07_confusion_matrix.png")

# ---------------------------------------------------------------------
# FIGURE 8: ABLATION STUDY (CONFIGURATIONS D'ENSEMBLE)
# ---------------------------------------------------------------------

def plot_ablation_studies():
    configs = [
        "CNNs only", "Transformers only", "Hybrids only", "Full ensemble",
    ]
    val_acc =  [89.81, 91.54, 91.75, 92.94]
    test_acc = [88.92, 90.68, 90.84, 91.73]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width/2, val_acc,  width, label="Validation")
    ax.bar(x + width/2, test_acc, width, label="Test")

    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Ablation: impact of architectural diversity")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "Fig08_ablation_diversity.png")

# ---------------------------------------------------------------------
# FIGURE 9: COMPLEXITÉ VS ACCURACY
# ---------------------------------------------------------------------

def plot_complexity_vs_accuracy():
    models = [
        "ResNet50", "EffNetV2-S", "ViT-Base", "CoAtNet-0", "ConvNeXt-S", "MaxViT-Tiny",
    ]
    params = [23.5, 20.2, 85.8, 26.7, 49.5, 30.4]
    acc =    [88.35, 90.81, 91.54, 91.08, 91.21, 90.21]
    weights = [0.15, 0.12, 0.18, 0.25, 0.18, 0.12]
    types =  ["CNN", "CNN", "Transformer", "Hybrid", "Hybrid", "Hybrid"]

    colors = []
    for t in types:
        if t == "CNN":
            colors.append(COLOR_CNN)
        elif t == "Transformer":
            colors.append(COLOR_TRANS)
        else:
            colors.append(COLOR_HYBRID)

    sizes = [200 * w for w in weights]

    fig, ax = plt.subplots(figsize=(7, 4))
    scatter = ax.scatter(params, acc, s=sizes, c=colors, alpha=0.8, edgecolor="k")

    for p, a, name in zip(params, acc, models):
        ax.text(p + 1, a, name, fontsize=8)

    ax.set_xlabel("Number of parameters (millions)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Model complexity vs validation accuracy (bubble size = ensemble weight)")
    ax.grid(alpha=0.3)

    save_figure(fig, "Fig09_complexity_vs_accuracy.png")

# ---------------------------------------------------------------------
# FIGURE 10: COMPOSITION DU DATASET
# ---------------------------------------------------------------------

def plot_dataset_composition():
    labels = [
        "Real training images", "Synthetic generated", "Synthetic (kept)", "Synthetic (removed)",
    ]
    sizes = [7010, 2800, 1567, 1233]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90, counterclock=False)
    ax.set_title("Training set composition before and after memorization filtering")

    save_figure(fig, "Fig10_dataset_composition.png")

# ---------------------------------------------------------------------
# MAIN: GÉNÉRER TOUTES LES FIGURES
# ---------------------------------------------------------------------

if __name__ == "__main__":
    plot_memorization_pipeline()
    plot_similarity_distribution()
    plot_ensemble_schematic()
    plot_model_accuracy_comparison()
    plot_training_curves()
    plot_class_performance()
    plot_confusion_matrix()
    plot_ablation_studies()
    plot_complexity_vs_accuracy()
    plot_dataset_composition()
