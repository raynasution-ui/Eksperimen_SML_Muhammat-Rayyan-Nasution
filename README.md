# Eksperimen_SML_Muhammat-Rayyan-Nasution

Repository ini berisi tahapan eksperimen (Kriteria 1) untuk proyek akhir Machine Learning System (MSML),
menggunakan dataset **Industrial Accidents in Brazil from News (G1 Portal, 2018–2022)**.

## Tujuan
Memprediksi tingkat keparahan (`degree`, skala 1–5) suatu kecelakaan industri berdasarkan
atribut lokasi, jenis industri, dan proses kerja yang tercatat pada berita.

## Struktur Folder

```
Eksperimen_SML_Muhammat-Rayyan-Nasution/
├── namadataset_raw/
│   └── industrial_accidents_in_brazil_from_news_EN.csv     # dataset mentah
├── preprocessing/
│   ├── Eksperimen_Muhammat-Rayyan-Nasution.ipynb            # eksperimen manual (Basic)
│   ├── automate_Muhammat-Rayyan-Nasution.py                 # preprocessing otomatis (Skilled)
│   └── namadataset_preprocessing/                           # hasil preprocessing (output)
│       ├── industrial_accidents_preprocessed.csv
│       ├── train.csv
│       └── test.csv
└── .github/workflows/
    └── preprocessing.yml                                    # CI preprocessing otomatis (Advanced, opsional)
```

## Level yang Dicapai
- **Basic** — data loading, EDA, dan preprocessing dilakukan manual di dalam notebook.
- **Skilled** — tahapan preprocessing dikonversi menjadi fungsi otomatis pada
  `automate_Muhammat-Rayyan-Nasution.py`, dapat dipanggil sebagai CLI (`python automate_Muhammat-Rayyan-Nasution.py`)
  maupun diimpor sebagai module (`from automate_Muhammat_Rayyan_Nasution import preprocess_data`).

## Cara Menjalankan

### 1. Notebook (manual)
Buka dan jalankan `preprocessing/Eksperimen_Muhammat-Rayyan-Nasution.ipynb`.

### 2. Script otomatis
```bash
cd preprocessing
python automate_Muhammat-Rayyan-Nasution.py \
    --input ../namadataset_raw/industrial_accidents_in_brazil_from_news_EN.csv \
    --output_dir namadataset_preprocessing
```

## Ringkasan Preprocessing
1. Menghapus kolom berkardinalitas tinggi/tidak relevan: `city`, `specific_industry_area`,
   `specific_process`, `specific_event`, `url`.
2. Mengisi missing value pada `process` dengan kategori `Unknown`; membuang baris dengan
   missing value pada kolom esensial lainnya.
3. Label Encoding pada kolom kategorikal: `state`, `industry_area`, `CNAE`, `process`, `event`.
4. Train-test split 80:20 dengan stratifikasi terhadap target `degree`.
5. Menyimpan hasil ke `namadataset_preprocessing/`.

Dataset hasil preprocessing pada folder ini akan digunakan pada tahap **Kriteria 2 (Membangun Model)**.
