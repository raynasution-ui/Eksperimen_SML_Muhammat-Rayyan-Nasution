"""
automate_Muhammat-Rayyan-Nasution.py

Fungsi otomatisasi preprocessing dataset "Industrial Accidents in Brazil from News".
Merupakan konversi dari tahapan eksperimen manual pada
`Eksperimen_Muhammat-Rayyan-Nasution.ipynb` menjadi fungsi yang dapat dipanggil
ulang (reusable) untuk menghasilkan data siap latih (train-ready data).

Kriteria: Skilled
Author  : Muhammat Rayyan Nasution
"""

import os
import argparse
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Kolom yang dibuang karena kardinalitas tinggi / tidak relevan sebagai fitur model
DROP_COLS = ["city", "specific_industry_area", "specific_process", "specific_event", "url"]

# Kolom kategorikal yang akan di-encode
CATEGORICAL_COLS = ["state", "industry_area", "CNAE", "process", "event"]

TARGET_COL = "degree"


def load_data(input_path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari path CSV."""
    df = pd.read_csv(input_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus kolom tidak relevan dan menangani missing value."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    if "process" in df.columns:
        df["process"] = df["process"].fillna("Unknown")

    # Baris dengan missing value pada kolom penting lainnya (mis. 'event') dibuang
    essential_cols = [c for c in df.columns if c != "process"]
    df = df.dropna(subset=essential_cols).reset_index(drop=True)

    return df


def encode_features(df: pd.DataFrame, categorical_cols=None) -> pd.DataFrame:
    """Melakukan Label Encoding pada seluruh kolom kategorikal."""
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_COLS

    df = df.copy()
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def preprocess_data(
    input_path: str,
    output_dir: str = "namadataset_preprocessing",
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = 42,
    save_output: bool = True,
):
    """
    Fungsi utama: menjalankan seluruh pipeline preprocessing secara otomatis
    dan mengembalikan data yang siap dilatih (train-ready data).

    Parameters
    ----------
    input_path : str
        Path ke file dataset mentah (CSV).
    output_dir : str
        Folder tujuan untuk menyimpan hasil preprocessing.
    target_col : str
        Nama kolom target/label.
    test_size : float
        Proporsi data test pada train-test split.
    random_state : int
        Seed untuk reprodusibilitas.
    save_output : bool
        Jika True, hasil preprocessing disimpan sebagai file CSV.

    Returns
    -------
    dict berisi X_train, X_test, y_train, y_test, dan df_clean
    """
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_features(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, "industrial_accidents_preprocessed.csv"), index=False)
        X_train.assign(**{target_col: y_train}).to_csv(
            os.path.join(output_dir, "train.csv"), index=False
        )
        X_test.assign(**{target_col: y_test}).to_csv(
            os.path.join(output_dir, "test.csv"), index=False
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "df_clean": df,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Preprocessing otomatis dataset Industrial Accidents in Brazil."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="../namadataset_raw/industrial_accidents_in_brazil_from_news_EN.csv",
        help="Path ke dataset mentah (CSV)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="namadataset_preprocessing",
        help="Folder tujuan hasil preprocessing",
    )
    args = parser.parse_args()

    result = preprocess_data(input_path=args.input, output_dir=args.output_dir)

    print("Preprocessing selesai.")
    print("X_train shape:", result["X_train"].shape)
    print("X_test shape :", result["X_test"].shape)
    print("Hasil disimpan di folder:", args.output_dir)


if __name__ == "__main__":
    main()
