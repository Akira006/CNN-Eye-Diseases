# Eksperimen 03 & 04 — Single-site, Pooled, dan Federated Learning

## Pertanyaan riset
> Kalau tiga rumah sakit (site A, B, C) tidak boleh saling berbagi data pasien, apakah **Federated Learning (FL)** bisa mendekati performa model yang dilatih dengan **semua data digabung**?

## Site & kelas
| Site | Dataset | Kelas yang dimiliki |
|---|---|---|
| A | Eye Diseases Classification (Kaggle) | cataract, DR, glaucoma, normal |
| B | MuReD (single-label) | DR, glaucoma (ODC, proxy), normal |
| C | Eye Disease Image Dataset Faridpur | DR, glaucoma, normal |

Label space mengikuti A (4 kelas). Cataract **hanya ada di A** → *label skew* (non-IID) yang realistis.

## Notebook 03 — dua batas pembanding
| Setting | Data training | Peran |
|---|---|---|
| `single_A`, `single_B`, `single_C` | hanya data site itu sendiri | **Lower bound**: kondisi tanpa kolaborasi |
| `pooled` | A + B + C digabung di satu tempat | **Upper bound**: kondisi ideal, tapi melanggar privasi |

## Notebook 04 — Federated Learning
| Setting | Cara kerja |
|---|---|
| `fedavg` | Tiap round: server kirim model global → tiap site training 1 epoch di datanya sendiri → server merata-rata weight (bobot = jumlah data site). Data tidak pernah keluar dari site. |
| `fedprox` | Sama seperti FedAvg + penalti μ/2·‖w − w_global‖² saat training lokal, supaya model lokal tidak "melenceng" terlalu jauh ketika data antar site sangat berbeda (non-IID). |

Budget dibuat setara: pooled 30 epoch ≈ FL 30 round × 1 epoch lokal (tiap gambar dilihat jumlah kali yang sama).

## Protokol evaluasi (sama untuk 03 & 04)
- Data & split: `splits_ABC.csv` (notebook 02). Test set **tidak pernah** dipakai memilih model.
- Model: EfficientNet-B0 ImageNet, full fine-tune (= E3 notebook 01), head 4 kelas di semua setting.
- 3 seed → mean ± std. Selisih yang masih di dalam std = "setara".
- Seleksi checkpoint: single-site → val site sendiri; pooled & FL → **rata-rata val macro-F1 per site**.
- **Matriks lintas site**: setiap model dites di test A, B, dan C.
- **Metrik utama: rata-rata macro-F1 per site** (macro-F1 atas kelas yang ada di site itu; A: 4, B & C: 3). Pelengkap: macro-F1 test gabungan, ROC-AUC, recall/specificity per kelas.
- **Analisis cataract**: recall cataract di test A + porsi prediksi "cataract" yang salah di B/C.
- **Gap closed** (per site X): (FL − single_X) / (pooled − single_X), dihitung di test X. 100% = FL menyamai pooled; 0% = FL tidak lebih baik dari training sendiri.

## Ekspektasi
single-site < FL ≤ pooled. FL bisa jatuh di bawah single-site kalau non-IID-nya parah (mis. B & C menarik model global menjauh dari cataract) — itu temuan, bukan kegagalan.

## Keterbatasan yang perlu ditulis
- Test glaucoma site B kecil (±13 gambar) → metrik glaucoma B tidak stabil.
- ODC (optic disc cupping) dipakai sebagai proxy glaucoma.
- Dataset A diduga berisi augmentasi (flip/noise); audit kebocoran split A (1,6%) adalah batas bawah → skor absolut test A mungkin optimistis. Perbandingan antar setting tetap adil karena test set sama.
- FL disimulasikan di satu mesin; FedAvg tanpa differential privacy/secure aggregation = *privacy-preserving secara arsitektur*, bukan jaminan privasi.
