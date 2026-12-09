import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


NUM_COLS = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways", "Hillshade_9am",
    "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points"
]

WILDERNESS_COLS = [f"Wilderness_Area{i}" for i in range(1, 5)]
SOIL_COLS = [f"Soil_Type{i}" for i in range(1, 41)]


def load_data(path):
    """Load a CSV dataset from disk."""
    return pd.read_csv(path)


def build_feature_table(df, target="Cover_Type"):
    """Build a summary table of feature types, ranges, missing counts, and unique counts."""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        n_unique = int(s.nunique())
        if col == target:
            role = "Target (Multiclass)"
            val_range = ", ".join(str(v) for v in sorted(s.unique().tolist()))
        elif col == "Id":
            role = "ID"
            val_range = f"{int(s.min())} to {int(s.max())}"
        elif col.startswith("Wilderness_Area") or col.startswith("Soil_Type"):
            role = "Binary Categorical"
            val_range = ", ".join(str(v) for v in sorted(s.unique().tolist()))
        else:
            role = "Numerical"
            val_range = f"{s.min():.0f} to {s.max():.0f}"

        rows.append({
            "Feature": col,
            "Dtype": str(df[col].dtype),
            "Role": role,
            "Values / Range": val_range,
            "Missing": int(df[col].isna().sum()),
            "Unique": n_unique
        })
    return pd.DataFrame(rows)


def clean_and_engineer(df, is_train=True, target="Cover_Type"):
    """
    Drop non-informative columns, engineer hydrology and aspect features,
    and zero-index the target column for XGBoost when is_train is True.
    """
    cols_to_drop = ["Id", "Soil_Type7", "Soil_Type15"]
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns]).copy()

    # Combine horizontal and vertical hydrology distances into Euclidean distance
    df_clean["Euclidean_Distance_To_Hydrology"] = np.sqrt(
        df_clean["Horizontal_Distance_To_Hydrology"] ** 2
        + df_clean["Vertical_Distance_To_Hydrology"] ** 2
    )

    # Convert compass Aspect (0 to 360 degrees) into cyclical sine and cosine features
    radians = df_clean["Aspect"] * np.pi / 180.0
    df_clean["Aspect_sin"] = np.sin(radians)
    df_clean["Aspect_cos"] = np.cos(radians)
    df_clean = df_clean.drop(columns=["Aspect"])

    if is_train and target in df_clean.columns:
        df_clean[target] = df_clean[target] - 1

    return df_clean


def split_data(df_clean, target="Cover_Type", random_state=42):
    """Perform a stratified 60% train, 20% validation, 20% test split."""
    X = df_clean.drop(columns=[target])
    y = df_clean[target]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def plot_single_histogram(df, col, target="Cover_Type", bins=30, save_path=None):
    """Plot a normalized step histogram with shared bins across all target classes."""
    classes = sorted(df[target].unique())
    _, edges = np.histogram(df[col].dropna(), bins=bins)

    plt.figure(figsize=(8, 5))
    for cls in classes:
        subset = df[df[target] == cls]
        plt.hist(
            subset[col],
            bins=edges,
            density=True,
            histtype="step",
            linewidth=1.6,
            label=f"Class {cls}"
        )
    plt.title(f"Distribution of {col} by Cover Type")
    plt.xlabel(col)
    plt.ylabel("Density")
    plt.legend(loc="upper right", fontsize="small")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def categorical_class_table(df, cols, target="Cover_Type"):
    """Compute the percentage of rows in each class where each binary feature equals 1."""
    table = df.groupby(target)[cols].mean() * 100.0
    return table.round(1)


def plot_confusion_matrix(y_true, y_pred, classes, title="Validation Confusion Matrix (XGBoost)", save_path=None):
    """Plot a confusion matrix using Matplotlib."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Cover Type",
        xlabel="Predicted Cover Type"
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()
