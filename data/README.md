# Dataset

Dataset **tidak** disimpan di repo. Semua training berjalan di Kaggle dengan dataset di-attach ke notebook.

| Site | Dataset | Sumber | Kelas yang dipakai | Lisensi |
|---|---|---|---|---|
| **A** | Eye Diseases Classification (EDC) | Kaggle: https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification | cataract, diabetic_retinopathy, glaucoma, normal | ODbL (cek ulang di halaman Kaggle) |
| **B** | Eye disease Classification Fundus image dataset (Sylhet Eye Hospital & Laser Centre, Bangladesh) | Kaggle: https://www.kaggle.com/datasets/mahin661/eye-disease-classification-fundus-image-dataset — DOI 10.34740/KAGGLE/DSV/15402471 | cataract, diabetic_retinopathy, glaucoma, normal | CC BY 4.0 |
| **C** | Eye Disease Image Dataset (Faridpur, Bangladesh — Sharmin et al., *Data in Brief* 57, 2024, 110979) | Mendeley Data: https://data.mendeley.com/datasets/s9bfhswzjb/1 — DOI 10.17632/s9bfhswzjb.1 | Diabetic Retinopathy, Glaucoma, Healthy (→ `normal`). **Tidak ada cataract.** | CC BY 4.0 |
| cadangan | Bajwa Hospital (Multi Eye Disease Dataset), India | Mendeley Data: https://data.mendeley.com/datasets/rgwpd4m785/3 | normal, cataract, glaucoma (±100/kelas) | CC BY 4.0 |

## Catatan per dataset

**A — EDC**
- 4.217 gambar, gabungan beberapa sumber publik (IDRiD, "Ocular Recognition"/ODIR, HRF, retinal_dataset, DRIVE).
- Karena sudah berisi ODIR, **ODIR-5K tidak dipakai** sebagai site lain (overlap).
- Diketahui ada duplikat → dedup (MD5 + pHash) wajib sebelum split.

**B — Sylhet**
- Dataset baru (2026), sudah ter-split 80/10/10 dari sumbernya → **digabung lalu di-split ulang** dengan pipeline yang sama.
- TODO: cek apakah ada gambar hasil augmentasi & cek overlap dengan A.

**C — Faridpur**
- Pakai folder **Original** saja (abaikan folder augmented ±16k gambar).
- Tidak ada di Kaggle sebagai dataset resmi → download **Original Dataset.zip** dari Mendeley.
- Zip asli **tidak bisa langsung di-upload ke Kaggle**: folder `Central Serous Chorioretinopathy [Color Fundus]` memakai karakter `[ ]` yang ditolak Kaggle.
  Solusi: buat zip berisi 3 folder yang dipakai saja → `eye-disease-faridpur-original_3class.zip` (Diabetic Retinopathy 1.509, Glaucoma 1.349, Healthy 1.024 = 3.882 gambar), upload sebagai **private Kaggle dataset** dengan nama yang mengandung `faridpur` (mis. `eye-disease-faridpur-original`).
- Studi lain menemukan grup duplikat dengan label berbeda → dedup wajib.
- Tidak punya kelas cataract → menghasilkan *label skew* alami di skenario FL.

## Checklist sebelum eksperimen multi-site (notebook 02)
- [ ] Dedup lintas A+B+C sekaligus (exact + near-duplicate)
- [ ] Harmonisasi nama kelas (`Healthy` → `normal`, dst.)
- [ ] Preprocessing seragam (crop border, pad, resize)
- [ ] Test set per site di-hold out, sama untuk single-site / pooled / FL

## Sitasi
Cantumkan sitasi setiap dataset di bagian References report (IEEE/APA) sesuai syarat lisensi atribusi.
