"""
Eye Disease Classification — Streamlit app
COMP6826001 Deep Learning Final Project (BINUS)

Jalankan dari root repo:
    streamlit run app/app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from inference import (CLASS_INFO, cam_outside_ratio, fundus_check, list_samples, load_model, overlay_cam,
                       predict_with_gradcam, preprocess)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = APP_DIR / 'models' / '03' / 'best_model_for_app.pt'
SAMPLE_DIR = APP_DIR / 'samples'
OUT = ROOT / 'outputs'

LOW_CONF = 0.60          # di bawah ini prediksi ditandai "kurang yakin"
LOW_MARGIN = 0.20        # selisih top-1 vs top-2 di bawah ini = ambigu
MAX_UPLOAD_MB = 15
SITE_NAME = {'A': 'Dataset A (EDC, Kaggle)', 'B': 'Dataset B (MuReD)', 'C': 'Dataset C (Faridpur)'}

st.set_page_config(page_title='Eye Disease Classifier', page_icon='👁️', layout='wide')
torch.set_num_threads(2)


@st.cache_resource(show_spinner='Memuat model...')
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_samples():
    return list_samples(SAMPLE_DIR)


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def show_figure(path, caption, width='stretch'):
    if Path(path).exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.caption(f'(Figure tidak ditemukan: {Path(path).relative_to(ROOT)})')


def pretty(c):
    return CLASS_INFO[c][0]


SHORT = {'cataract': 'Cataract', 'diabetic_retinopathy': 'DR', 'glaucoma': 'Glaucoma', 'normal': 'Normal'}


@st.cache_data
def thumbnail(path, size=240):
    """Thumbnail persegi (pad hitam) supaya grid contoh rapi."""
    im = Image.open(path).convert('RGB')
    im.thumbnail((size, size))
    canvas = Image.new('RGB', (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


# ============================================================================ header
st.title('👁️ Eye Disease Classification dari Citra Fundus')
st.caption('EfficientNet-B0 (fine-tune) yang dilatih secara *pooled* pada 3 dataset fundus (A + B + C) · '
           'COMP6826001 Deep Learning — BINUS University')
st.warning('**Bukan alat diagnosis medis.** Aplikasi ini prototipe riset untuk keperluan akademik. '
           'Hasil prediksi tidak boleh dipakai untuk keputusan klinis — konsultasikan ke dokter mata.', icon='⚠️')

try:
    model, meta = get_model()
except Exception as e:
    st.error(f'Model gagal dimuat dari `{MODEL_PATH.relative_to(ROOT)}`: {e}')
    st.stop()
CLASSES = meta['classes']

tab_pred, tab_res, tab_about = st.tabs(['🔍 Prediksi', '📊 Hasil Eksperimen', 'ℹ️ Tentang'])

# ============================================================================ tab prediksi
with tab_pred:
    col_in, col_out = st.columns([1, 1.6], gap='large')

    with col_in:
        st.subheader('1. Pilih gambar')
        source = st.radio('Sumber gambar', ['Upload gambar sendiri', 'Pakai contoh gambar'], horizontal=True,
                          label_visibility='collapsed')
        img, sample = None, None

        if source == 'Upload gambar sendiri':
            up = st.file_uploader('Upload citra fundus retina', type=['jpg', 'jpeg', 'png', 'tif', 'tiff', 'bmp'],
                                  help='Citra fundus berwarna (foto bagian belakang mata). Maks. '
                                       f'{MAX_UPLOAD_MB} MB.')
            if up is not None:
                if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f'File terlalu besar ({up.size / 1e6:.1f} MB). Maksimal {MAX_UPLOAD_MB} MB.')
                else:
                    try:
                        img = Image.open(up)
                        img.load()
                        img = img.convert('RGB')
                    except (UnidentifiedImageError, OSError):
                        st.error('File tidak bisa dibaca sebagai gambar. Coba file JPG/PNG lain.')
                        img = None
            st.caption('Tidak punya citra fundus? Pilih **Pakai contoh gambar** di atas.')
        else:
            samples = get_samples()
            if not samples:
                st.info('Belum ada contoh gambar di `app/samples/`.')
            else:
                st.caption('Contoh diambil dari **test set** (tidak pernah dipakai saat training). '
                           'Label asli ditampilkan supaya prediksi bisa dicek.')
                sites = sorted({s['site'] for s in samples})
                site = st.selectbox('Dataset', sites, format_func=lambda s: SITE_NAME.get(s, s))
                options = [s for s in samples if s['site'] == site]
                cols = st.columns(3)
                for i, s in enumerate(options):
                    with cols[i % 3]:
                        st.image(thumbnail(SAMPLE_DIR / s['file']), width='stretch')
                        if st.button(f"{SHORT[s['label']]} #{s['file'].rsplit('_', 1)[-1][:-4]}",
                                     key=f"btn_{s['file']}", width='stretch'):
                            st.session_state['sample_file'] = s['file']
                chosen = st.session_state.get('sample_file')
                sample = next((s for s in options if s['file'] == chosen), None)
                if sample is not None:
                    img = Image.open(SAMPLE_DIR / sample['file']).convert('RGB')
                else:
                    st.caption('Klik salah satu tombol di bawah gambar.')

        if img is not None:
            st.image(img, caption='Gambar input', width=380)

    with col_out:
        st.subheader('2. Hasil')
        if img is None:
            st.info('Pilih atau upload gambar dulu.')
        else:
            # ---- validasi input
            for w in fundus_check(img):
                st.warning(f'**Gambar mungkin bukan citra fundus:** {w} Hasil di bawah bisa tidak bermakna.',
                           icon='🧐')

            with st.spinner('Memprediksi...'):
                x, img224 = preprocess(img, meta)
                probs, cam, top = predict_with_gradcam(model, x)
            order = np.argsort(probs)[::-1]
            pred, conf = CLASSES[top], float(probs[top])
            margin = float(probs[order[0]] - probs[order[1]])

            # ---- prediksi utama
            m1, m2, m3 = st.columns(3)
            m1.metric('Prediksi', pretty(pred))
            m2.metric('Confidence', f'{conf * 100:.1f}%')
            if sample is not None:
                m3.metric('Label asli', pretty(sample['label']))
                if sample['label'] == pred:
                    st.success('Prediksi **sesuai** dengan label asli.', icon='✅')
                else:
                    st.error(f"Prediksi **tidak sesuai** — label asli {pretty(sample['label'])}. Model tidak "
                             'selalu benar; contoh ini sengaja tetap ditampilkan.', icon='❌')
            st.write(f'**{pretty(pred)}** — {CLASS_INFO[pred][1]}')

            if conf < LOW_CONF or margin < LOW_MARGIN:
                st.warning(f'Model **kurang yakin** (confidence {conf * 100:.0f}%, selisih dengan kelas kedua '
                           f'{margin * 100:.0f} poin). Perlakukan hasil ini dengan hati-hati.', icon='⚠️')

            # ---- probabilitas semua kelas
            st.markdown('**Probabilitas per kelas**')
            for i in order:
                c1, c2 = st.columns([1.2, 3])
                c1.write(pretty(CLASSES[i]))
                c2.progress(float(probs[i]), text=f'{probs[i] * 100:.1f}%')

            # ---- Grad-CAM
            st.markdown('**Grad-CAM — bagian gambar yang paling memengaruhi prediksi**')
            target = st.selectbox('Tampilkan Grad-CAM untuk kelas', CLASSES, index=int(top), format_func=pretty)
            t_idx = CLASSES.index(target)
            if t_idx != top:
                _, cam, _ = predict_with_gradcam(model, x, target=t_idx)
            g1, g2 = st.columns(2)
            g1.image(img224, caption='Setelah preprocessing (crop + resize 224)', width='stretch')
            g2.image(overlay_cam(img224, cam), caption=f'Grad-CAM: {pretty(target)}', width='stretch')
            outside = cam_outside_ratio(img224, cam)
            st.caption(f'Atensi di luar area retina: **{outside * 100:.1f}%**. Idealnya kecil; kalau besar, model '
                       'mungkin melihat hal di luar retina (border, label, artefak) — tanda *shortcut learning*.')

            if sample is not None:
                st.caption(f"Sumber contoh: {sample['source']} — file asli `{sample['original_file']}` "
                           f"({sample['license']}).")

    with st.expander('Bagaimana gambar diproses?'):
        st.markdown(
            '1. Border hitam di sekitar fundus dipotong (piksel dengan nilai maks. ≤ 10 dianggap background).\n'
            '2. Gambar di-*pad* menjadi persegi lalu di-resize ke 256 × 256, kemudian 224 × 224.\n'
            '3. Dinormalisasi dengan mean/std ImageNet, lalu masuk EfficientNet-B0.\n\n'
            'Langkah ini **identik** dengan preprocessing saat training, supaya hasil app konsisten dengan hasil '
            'evaluasi di notebook.')

# ============================================================================ tab hasil
with tab_res:
    st.subheader('Ringkasan eksperimen')
    st.markdown('Semua angka = **mean ± std dari 3 seed** (42, 123, 2024), metrik **macro-F1** pada test set.')

    st.markdown('#### 1 · Memilih arsitektur (Dataset A saja)')
    t01 = read_csv(OUT / '01_datasetA_centralized' / 'results' / 'summary_mean_std.csv')
    if t01 is not None:
        names = {'E1_scratch': 'E1 · CNN scratch', 'E2_effb0_frozen': 'E2 · EffNet-B0 frozen',
                 'E3_effb0_ft': 'E3 · EffNet-B0 fine-tune', 'E4_effb0_ft_noaug': 'E4 · E3 tanpa augmentation',
                 'E5_effb0_ft_cw': 'E5 · E3 + class weight'}
        t = t01[['exp', 'val_macro_f1', 'test_acc', 'test_macro_f1', 'test_auc_ovr']].copy()
        t['exp'] = t['exp'].map(lambda e: names.get(e, e))
        t.columns = ['Eksperimen', 'Val macro-F1', 'Test accuracy', 'Test macro-F1', 'Test ROC-AUC']
        st.dataframe(t, hide_index=True, width='stretch')
    st.caption('Fine-tune penuh EfficientNet-B0 (E3) jauh lebih baik dari CNN scratch; augmentation & class weight '
               'efeknya kecil. E3 dipakai sebagai setting standar berikutnya.')

    st.markdown('#### 2 · Model satu dataset tidak bisa dipakai di dataset lain')
    z = read_csv(OUT / '02_prepare_ABC_dedup_split' / 'results' / 'zero_shot_modelA_per_site.csv')
    if z is not None:
        zz = z[['site', 'n_test', 'acc', 'macro_f1_present']].copy()
        zz.columns = ['Test di site', 'Jumlah gambar test', 'Accuracy', 'Macro-F1']
        st.dataframe(zz.round(3), hide_index=True, width='stretch')
    st.caption('Model terbaik Dataset A anjlok ke macro-F1 ±0.3 di dataset B dan C (88% gambar B diprediksi DR).')

    st.markdown('#### 3 · Single-site vs Federated Learning vs Pooled (A + B + C)')
    t05 = read_csv(OUT / '05_fl_convergence' / 'results' / 'summary_all_settings_incl_04.csv')
    if t05 is not None:
        label = {'single_A': 'Single-site A', 'single_B': 'Single-site B', 'single_C': 'Single-site C',
                 'pooled': 'Pooled (A+B+C) — model app ini', 'fedavg': 'FedAvg 30 round',
                 'fedprox': 'FedProx 30 round', 'fedavg_long': 'FedAvg sampai konvergen'}
        t = t05.rename(columns={t05.columns[0]: 'setting'}).copy()
        t['setting'] = t['setting'].map(lambda s: label.get(s, s))
        t = t.rename(columns={'setting': 'Training', 'A_macro_f1': 'Test A', 'B_macro_f1': 'Test B',
                              'C_macro_f1': 'Test C', 'mean_per_site': 'Rata-rata per site',
                              'pooled_test_f1': 'Test gabungan', 'A_recall_cataract': 'Recall cataract (A)',
                              'gap_closed': 'Gap closed'})
        st.dataframe(t.fillna(''), hide_index=True, width='stretch')
    show_figure(OUT / '05_fl_convergence' / 'figures' / 'all_settings_incl_04.png',
                'Rata-rata macro-F1 per site untuk semua setting training', width=820)
    st.markdown(
        '- **Single-site** hanya bagus di dataset sendiri (rata-rata ±0.52).\n'
        '- **Pooled** paling bagus di semua site (0.891) — dipakai sebagai model aplikasi ini.\n'
        '- **Federated Learning** menutup ±64–72% gap tanpa memindahkan data antar site, tetapi site kecil (B) '
        'dan kelas yang hanya ada di satu site (cataract) dirugikan.')

    with st.expander('Figure lainnya'):
        c1, c2 = st.columns(2)
        with c1:
            show_figure(OUT / '03_singlesite_vs_pooled' / 'figures' / 'cross_site_macro_f1_heatmap.png',
                        'Macro-F1 lintas site (baris = data training, kolom = test)')
            show_figure(OUT / '01_datasetA_centralized' / 'figures' / 'gradcam_correct.png',
                        'Grad-CAM contoh prediksi benar (Dataset A)')
        with c2:
            show_figure(OUT / '02_prepare_ABC_dedup_split' / 'figures' / 'zero_shot_confusion_matrices.png',
                        'Confusion matrix zero-shot model A di site B dan C')
            show_figure(OUT / '05_fl_convergence' / 'figures' / 'convergence_val_curves.png',
                        'Kurva validasi FedAvg sampai konvergen')

# ============================================================================ tab tentang
with tab_about:
    st.subheader('Tentang aplikasi')
    st.markdown(f"""
**Tugas:** klasifikasi citra fundus retina ke 4 kelas — {', '.join(pretty(c) for c in CLASSES)}.

**Model:** EfficientNet-B0 (pretrained ImageNet, full fine-tune), dilatih *pooled* pada gabungan 3 dataset.
Checkpoint: `{meta.get('tag', '-')}` · val macro-F1 rata-rata per site {meta.get('val_score', float('nan')):.3f} ·
test macro-F1 rata-rata per site {meta.get('test_mean_per_site_f1', float('nan')):.3f}.

**Dataset**
| Site | Dataset | Kelas | Lisensi |
|---|---|---|---|
| A | Eye Diseases Classification (Kaggle) | 4 kelas | ODbL |
| B | MuReD (Mendeley Data) | DR, glaucoma (proxy ODC), normal | CC BY 4.0 |
| C | Eye Disease Image Dataset, Faridpur (Mendeley Data) | DR, glaucoma, normal | CC BY 4.0 |

**Keterbatasan yang perlu diketahui**
- Hanya mengenali 4 kelas di atas. Penyakit lain (mis. AMD, myopia) akan "dipaksa" masuk ke salah satu kelas.
- Contoh **cataract** hanya berasal dari Dataset A, dan di dataset A resolusi/format file berkorelasi dengan kelas —
  ada risiko model mengenali sumber gambar, bukan penyakitnya.
- Glaucoma di dataset B memakai label *optic disc cupping* sebagai proxy.
- Performa di kamera/rumah sakit lain yang tidak ada di data training belum teruji.
- Gambar yang diupload hanya diproses di memori untuk prediksi dan tidak disimpan oleh aplikasi.

Kode, notebook, dan hasil lengkap ada di repository GitHub project.
""")
