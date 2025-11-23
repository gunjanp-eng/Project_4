import os
import tarfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from tqdm import tqdm

# ----- CONFIG -----
DATA_DIR = "data"
TAR_PATH = "data/tcga_data.tar.gz"
SAMPLE_SHEET = "data/gdc_sample_sheet.tsv"
GENE_NAME = "NKX2-1"
OUTPUT_PLOT = "nkx2_1_boxplot.png"
# -------------------

def extract_tar():
    """Extracts the tar.gz file if not already extracted."""
    if os.path.exists(TAR_PATH):
        print(f"Found tar file: {TAR_PATH}")
        print("Extracting...")
        try:
            with tarfile.open(TAR_PATH, "r:gz") as tar:
                tar.extractall(DATA_DIR)
            print("Extraction complete.\n")
        except Exception as e:
            print(f"Error extracting tar.gz: {e}")
    else:
        print("No tar file found, skipping extraction.\n")

def main():
    # Extract data if needed
    extract_tar()

    # Load sample sheet
    sample_sheet = pd.read_csv(SAMPLE_SHEET, sep="\t")
    expanded_rows = []

    for _, row in sample_sheet.iterrows():
        sample_types = str(row.get("Sample Type", "")).split(",")
        for stype in sample_types:
            stype = stype.strip()
            if stype in ["Primary Tumor", "Solid Tissue Normal"]:
                new_row = row.copy()
                new_row["Sample Type"] = stype
                expanded_rows.append(new_row)

    sample_sheet = pd.DataFrame(expanded_rows)
    sample_sheet = sample_sheet.drop(columns=[
        "Data Category", "Data Type", "Project ID",
        "Case ID", "Sample ID"
    ], errors="ignore")

    if sample_sheet.empty:
        raise ValueError("No valid sample types found!")

    records = []

    for _, row in tqdm(sample_sheet.iterrows(), total=len(sample_sheet)):
        file_id = row["File ID"]
        file_name = row["File Name"]
        sample_type = row["Sample Type"]

        file_path = os.path.join(DATA_DIR, file_id, file_name)

        if not os.path.exists(file_path):
            print(f"Missing file: {file_path}")
            continue

        try:
            df = pd.read_csv(file_path, sep="\t", comment="#")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        try:
            gene_row = df[df["gene_name"].str.upper() == GENE_NAME.upper()]
            if gene_row.empty:
                continue

            tpm = gene_row["tpm_unstranded"].values[0]
            records.append({
                "file_id": file_id,
                "sample_id": file_name.split('.')[0],
                "TPM": tpm,
                "type": sample_type
            })

        except Exception as e:
            print(f"Error gene info {file_path}: {e}")
            continue

    expr_df = pd.DataFrame(records)

    expr_df = expr_df[expr_df["type"].isin(["Primary Tumor", "Solid Tissue Normal"])]

    if expr_df.empty:
        raise ValueError(f"No {GENE_NAME} expression data found!")

    expr_df["log2_TPM"] = np.log2(expr_df["TPM"] + 1)

    tumor = expr_df[expr_df["type"] == "Primary Tumor"]["log2_TPM"]
    normal = expr_df[expr_df["type"] == "Solid Tissue Normal"]["log2_TPM"]

    p_value = mannwhitneyu(tumor, normal)[1] if len(tumor) > 0 and len(normal) > 0 else np.nan

    # Plot
    plt.figure(figsize=(6, 8))
    sns.boxplot(data=expr_df, x="type", y="log2_TPM", notch=True)
    sns.stripplot(data=expr_df, x="type", y="log2_TPM", color="black", size=3, jitter=True, alpha=0.6)

    plt.title(f"Lung Adenocarcinoma ({GENE_NAME})", fontsize=13, pad=25)
    plt.ylabel("Log2(TPM + 1)", fontsize=12)
    plt.xlabel("")

    # Add sample sizes
    for i, t in enumerate(["Solid Tissue Normal", "Primary Tumor"]):
        n = len(expr_df[expr_df["type"] == t])
        plt.text(i, expr_df["log2_TPM"].min() - 0.25, f"n = {n}", ha="center")

    # Add p-value
    if not np.isnan(p_value):
        plt.text(0.5, expr_df["log2_TPM"].max() + 0.2, f"p = {p_value:.2e}", ha="center")

    plt.tight_layout()

    # Save plot
    plt.savefig(OUTPUT_PLOT, dpi=300)
    print(f"Plot saved as {OUTPUT_PLOT}")
    print(f"p-value = {p_value:.2e}")


if __name__ == "__main__":
    main()
