# Eye Disease Classification from Fundus Images — CNN, Centralized vs Federated Learning

**Course:** COMP6826001 Deep Learning — Final Project, BINUS University
**Task:** Multi-class classification citra fundus retina ke 4 kelas: `cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`

> ⚠️ **Disclaimer:** Project ini adalah prototipe riset untuk keperluan akademik, **bukan alat diagnosis medis**. Hasil prediksi tidak boleh dipakai untuk keputusan klinis.

---

## Ringkasan

Project ini membangun dan mengevaluasi model CNN untuk klasifikasi penyakit mata dari citra fundus, dalam dua tahap:

1. **Single-site (Dataset A)** — membandingkan CNN dari nol (*scratch*) dengan EfficientNet-B0 pretrained (frozen vs fine-tune), plus ablation augmentation dan class weighting.
2. **Multi-site (Dataset A, B, C)** — membandingkan tiga skenario training:
   - **Single-site**: tiap site melatih model hanya dengan datanya sendiri (*lower bound*)
   - **Federated Learning (FedAvg / FedProx)**: site berkolaborasi lewat agregasi weight, data tidak pernah keluar dari site
   - **Centralized pooled**: semua data digabung (*upper bound*)

Pertanyaan utama tahap 2: *seberapa dekat performa FL dengan pooled training, dan apakah FL lebih baik daripada training di satu site saja?*

---

## Struktur repo

```
notebooks/   Notebook training — dijalankan di Kaggle (GPU, Internet ON)
outputs/     Hasil yang di-download dari /kaggle/working (satu folder per notebook)
app/         Aplikasi Streamlit (inference + Grad-CAM)
data/        Dataset TIDAK di-commit — lihat data/README.md untuk link & lisensi
report/      Proposal, figure final, laporan akhir
video/       Naskah demo video (< 5 menit)
docs/        Brief tugas, contribution log
```

## Alur notebook

| # | Notebook | Isi | Status |
|---|---|---|---|
| 01 | `notebooks/01_datasetA_centralized.ipynb` | Dataset A: audit, dedup, group-aware split, eksperimen E1–E5, Grad-CAM, export model | ⏳ |
| 02 | `notebooks/02_prepare_ABC_dedup_split.ipynb` | Dedup lintas A+B+C, harmonisasi label, split per site | ⏳ |
| 03 | `notebooks/03_singlesite_vs_pooled.ipynb` | Single-site (A, B, C) vs centralized pooled (A+B+C) | ⏳ |
| 04 | `notebooks/04_federated_fedavg.ipynb` | Federated Learning dengan A, B, C sebagai client | ⏳ |

---

## Dataset

| Site | Dataset | Asal | Kelas | Lisensi |
|---|---|---|---|---|
| A | Eye Diseases Classification (EDC), Kaggle | Gabungan beberapa dataset publik (IDRiD, ODIR, HRF, dll.) | 4 kelas | ODbL |
| B | Eye disease Classification Fundus image dataset, Kaggle | Sylhet Eye Hospital & Laser Centre, Bangladesh | 4 kelas | CC BY 4.0 |
| C | Eye Disease Image Dataset (Sharmin et al., 2024), Mendeley | 2 rumah sakit mata di Faridpur, Bangladesh | DR, glaucoma, normal (**tanpa cataract**) | CC BY 4.0 |

Link, DOI, dan catatan lengkap ada di [`data/README.md`](data/README.md).

---

## Metodologi (ringkas)

**Data cleaning & split**
- Exact duplicate (MD5) dihapus; duplikat yang labelnya beda antar kelas dibuang.
- Near-duplicate (perceptual hash) dikelompokkan ke satu *group* supaya tidak terpecah ke train dan test.
- Split **70/15/15** dengan `StratifiedGroupKFold` (proporsi kelas terjaga, tidak ada group leakage), disimpan ke `splits.csv`.
- Audit resolusi per kelas untuk mendeteksi potensi *shortcut learning* (model belajar sumber/kamera, bukan penyakit).

**Preprocessing**
Crop border hitam fundus → pad menjadi persegi → resize 256 → input model 224 × 224, normalisasi ImageNet. Preprocessing yang **sama persis** dipakai di app.

**Eksperimen Dataset A**

| ID | Model | Mode | Augmentation | Class weight |
|---|---|---|---|---|
| E1 | CNN scratch (5 blok conv) | full training | ✓ | ✗ |
| E2 | EfficientNet-B0 (ImageNet) | frozen backbone | ✓ | ✗ |
| E3 | EfficientNet-B0 (ImageNet) | full fine-tune | ✓ | ✗ |
| E4 | EfficientNet-B0 (ImageNet) | full fine-tune | ✗ | ✗ |
| E5 | EfficientNet-B0 (ImageNet) | full fine-tune | ✓ | ✓ |

**Protokol evaluasi**
- Tiap eksperimen dijalankan dengan **3 seed** (42, 123, 2024) → hasil dilaporkan sebagai **mean ± std**. Split data dikunci (`SPLIT_SEED = 42`), jadi variasi yang terukur murni berasal dari proses training.
- Pemilihan model & early stopping memakai **validation macro-F1**. Test set hanya dipakai untuk pelaporan akhir.
- Metrik: accuracy, macro-F1, ROC-AUC (one-vs-rest), precision, recall (sensitivity), specificity per kelas, confusion matrix.
- Explainability: **Grad-CAM** + rasio atensi di luar area fundus sebagai indikator shortcut.

---

## Hasil

> Diisi setelah eksperimen selesai (sumber: `outputs/01_datasetA_centralized/results/summary_mean_std.csv`).

| ID | Val macro-F1 | Test accuracy | Test macro-F1 | Test ROC-AUC |
|---|---|---|---|---|
| E1 | – | – | – | – |
| E2 | – | – | – | – |
| E3 | – | – | – | – |
| E4 | – | – | – | – |
| E5 | – | – | – | – |

---

## Cara menjalankan

### Training (Kaggle)
1. Upload notebook dari `notebooks/` ke Kaggle.
2. Attach dataset (lihat `data/README.md`).
3. Settings: **Accelerator = GPU (T4 / P100)**, **Internet = ON** (untuk download pretrained weight).
4. Jalankan dulu dengan `QUICK_RUN = True` sebagai smoke test, lalu `QUICK_RUN = False` untuk run penuh lewat **Save Version → Save & Run All**.
5. Download hasil dari tab Output: `splits.csv`, `results/`, `figures/`, `best_model_for_app.pt` → simpan ke `outputs/<nama_notebook>/`. Folder `cache/` dan `checkpoints/` tidak perlu di-download.

Run yang sudah selesai otomatis di-skip kalau notebook dijalankan ulang dengan output yang sama, jadi aman kalau sesi Kaggle terputus.

### App (lokal)
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
Salin `best_model_for_app.pt` ke `app/models/` sebelum menjalankan app.

---

## Etika & keterbatasan
- Dataset A merupakan gabungan beberapa sumber → risiko shortcut learning, dicek lewat audit resolusi dan Grad-CAM.
- Tidak ada patient ID asli; pengelompokan near-duplicate dengan pHash adalah aproksimasi.
- Site B dan C sama-sama berasal dari Bangladesh → keragaman geografis terbatas.
- Site C tidak memiliki kelas cataract → *label skew* antar site.
- FedAvg tanpa differential privacy / secure aggregation bersifat *privacy-preserving secara arsitektur*, bukan jaminan privasi penuh.
- App tidak menyimpan gambar yang di-upload pengguna.

---

## Referensi dataset
Sitasi lengkap setiap dataset tercantum di [`data/README.md`](data/README.md) dan di bagian References laporan.

## Tim
Pembagian kerja dan log kontribusi: [`docs/contribution_log.md`](docs/contribution_log.md).
