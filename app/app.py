"""
Klasifikasi penyakit mata dari citra fundus (Streamlit).
COMP6826001 Deep Learning, Final Project, BINUS University.

Jalankan dari root repo:
    streamlit run app/app.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, UnidentifiedImageError

from inference import (CLASS_INFO, cam_outside_ratio, fundus_check, input_gate, list_samples, load_model, load_ood,
                       overlay_cam, predict_with_gradcam, preprocess)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = APP_DIR / 'models' / '03' / 'best_model_for_app.pt'
OOD_PATH = APP_DIR / 'models' / '03' / 'ood_stats.npz'    # hasil notebook 07; kalau belum ada, hanya cek sudut gelap
SAMPLE_DIR = APP_DIR / 'samples'
OUT = ROOT / 'outputs'

LOW_CONF = 0.60          # confidence di bawah ini = model kurang yakin
LOW_MARGIN = 0.20        # selisih top-1 dan top-2 di bawah ini = prediksi ambigu
HIGH_OUTSIDE = 0.30      # atensi Grad-CAM di luar retina di atas ini diberi catatan
MAX_UPLOAD_MB = 15
SITE_NAME = {'A': 'Dataset A (Eye Diseases Classification, Kaggle)',
             'B': 'Dataset B (MuReD)',
             'C': 'Dataset C (Faridpur)'}
SHORT = {'cataract': 'Cataract', 'diabetic_retinopathy': 'DR', 'glaucoma': 'Glaucoma', 'normal': 'Normal'}

st.set_page_config(page_title='Klasifikasi Penyakit Mata', layout='wide')
torch.set_num_threads(2)

# Tema default dark. Streamlit sendiri hanya mengikuti setelan sistem dan menulis "System" ke browser saat load,
# jadi kunjungan pertama (belum ada penanda) dipaksa ke Dark lalu halaman dimuat ulang sekali. Setelah itu pengguna
# bebas pindah ke Light atau System lewat menu titik tiga di kanan atas (Settings), dan pilihannya tidak ditimpa lagi.
_THEME_JS = """<script>
try {
  const w = window.parent;
  if (w.localStorage.getItem('eye_app_theme_init') === null) {
    w.localStorage.setItem('eye_app_theme_init', '1');
    w.localStorage.setItem('stActiveTheme-' + w.location.pathname + '-v2', JSON.stringify('Dark'));
    w.location.reload();
  }
} catch (e) {}
</script>"""
if hasattr(st, 'iframe'):          # Streamlit baru: components.html dijadwalkan dihapus
    st.iframe(_THEME_JS, height=1)
else:
    components.html(_THEME_JS, height=0)


@st.cache_resource(show_spinner='Memuat model...')
def get_model():
    return load_model(MODEL_PATH)


@st.cache_resource
def get_ood():
    return load_ood(OOD_PATH)


@st.cache_data
def get_samples():
    return list_samples(SAMPLE_DIR)


@st.cache_data
def thumbnail(path, size=240):
    """Thumbnail persegi dengan padding hitam supaya grid contoh rapi."""
    im = Image.open(path).convert('RGB')
    im.thumbnail((size, size))
    canvas = Image.new('RGB', (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def show_figure(path, caption, width='stretch'):
    if Path(path).exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.caption(f'Figure belum tersedia: {Path(path).relative_to(ROOT)}')


def pretty(c):
    return CLASS_INFO[c][0]


# ============================================================================ header
st.title('Klasifikasi Penyakit Mata dari Citra Fundus')
st.caption('EfficientNet-B0 hasil fine-tune, dilatih pooled dari tiga dataset fundus (A, B, C). '
           'Final Project COMP6826001 Deep Learning, BINUS University.')
st.warning('Ini prototipe riset untuk tugas kuliah, bukan alat diagnosis medis. Jangan dipakai untuk keputusan '
           'klinis. Kalau ada keluhan pada mata, periksakan ke dokter mata.')

try:
    model, meta = get_model()
except Exception as e:
    st.error(f'Model tidak bisa dimuat dari `{MODEL_PATH.relative_to(ROOT)}`. Detail: {e}')
    st.stop()
CLASSES = meta['classes']

tab_pred, tab_res, tab_about = st.tabs(['Prediksi', 'Hasil eksperimen', 'Tentang model'])

# ============================================================================ tab prediksi
with tab_pred:
    col_in, col_out = st.columns([1, 1.6], gap='large')

    with col_in:
        st.subheader('Gambar fundus')
        source = st.radio('Sumber gambar', ['Upload gambar', 'Pakai contoh'], horizontal=True,
                          label_visibility='collapsed')
        img, sample = None, None

        if source == 'Upload gambar':
            up = st.file_uploader(f'Upload citra fundus (JPG, PNG, TIF, BMP, maks. {MAX_UPLOAD_MB} MB)',
                                  type=['jpg', 'jpeg', 'png', 'tif', 'tiff', 'bmp'],
                                  help='Citra fundus adalah foto berwarna bagian belakang mata (retina).')
            if up is not None:
                if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f'Ukuran file {up.size / 1e6:.1f} MB melebihi batas {MAX_UPLOAD_MB} MB.')
                else:
                    try:
                        img = Image.open(up)
                        img.load()
                        img = img.convert('RGB')
                    except (UnidentifiedImageError, OSError):
                        st.error('File ini tidak bisa dibuka sebagai gambar. Coba file JPG atau PNG lain.')
                        img = None
            st.caption('Belum punya citra fundus? Pindah ke **Pakai contoh**.')
        else:
            samples = get_samples()
            if not samples:
                st.info('Folder `app/samples/` belum berisi contoh gambar.')
            else:
                st.caption('Contoh diambil dari test set, jadi tidak pernah dipakai saat training. '
                           'Label aslinya ditampilkan sebagai pembanding.')
                sites = sorted({s['site'] for s in samples})
                site = st.selectbox('Dataset asal contoh', sites, format_func=lambda s: SITE_NAME.get(s, s))
                options = [s for s in samples if s['site'] == site]
                cols = st.columns(3)
                for i, s in enumerate(options):
                    with cols[i % 3]:
                        st.image(thumbnail(SAMPLE_DIR / s['file']), width='stretch')
                        if st.button(f"{SHORT[s['label']]} {s['file'].rsplit('_', 1)[-1][:-4]}",
                                     key=f"btn_{s['file']}", width='stretch'):
                            st.session_state['sample_file'] = s['file']
                st.caption('DR = Diabetic Retinopathy. Klik contoh untuk melihat prediksinya.')
                chosen = st.session_state.get('sample_file')
                sample = next((s for s in options if s['file'] == chosen), None)
                if sample is not None:
                    img = Image.open(SAMPLE_DIR / sample['file']).convert('RGB')

        if img is not None:
            st.image(img, caption='Gambar yang diprediksi', width=380)

    with col_out:
        st.subheader('Hasil prediksi')
        if img is None:
            st.info('Upload gambar atau pilih contoh di sebelah kiri. Hasilnya muncul di sini.')
        else:
            with st.spinner('Memprediksi...'):
                t0 = time.perf_counter()
                x, img224 = preprocess(img, meta)
                probs, cam, top, feat = predict_with_gradcam(model, x)
                gate = input_gate(img, feat, get_ood())
                infer_ms = (time.perf_counter() - t0) * 1000
            order = np.argsort(probs)[::-1]
            pred, conf = CLASSES[top], float(probs[top])
            margin = float(probs[order[0]] - probs[order[1]])

            show = gate['accepted']
            if not gate['accepted']:
                st.error('**Gambar ini kemungkinan bukan citra fundus, jadi prediksinya tidak ditampilkan.** '
                         + ' '.join(gate['reasons'])
                         + ' Model ini hanya mengenal 4 kelas fundus dan akan tetap memilih salah satunya untuk gambar '
                           'apa pun, sering dengan confidence tinggi, jadi hasilnya tidak bermakna.')
                show = st.checkbox('Tetap tampilkan prediksi (tidak disarankan)', key='force_show')
            else:
                for w in fundus_check(img):
                    st.warning(f'Gambar ini mungkin bukan citra fundus. {w} Hasil prediksi bisa jadi tidak bermakna.')

            if show:
                if not gate['accepted']:
                    st.warning('Prediksi di bawah ditampilkan atas permintaan, untuk gambar yang tidak lolos pemeriksaan '
                               'input. Jangan dipakai sebagai hasil.')
                with st.container(border=True):
                    m1, m2, m3 = st.columns([2.2, 1, 1.4])
                    m1.metric('Prediksi', pretty(pred))
                    m2.metric('Confidence', f'{conf * 100:.1f}%')
                    if sample is not None:
                        m3.metric('Label asli', pretty(sample['label']))
                    st.write(CLASS_INFO[pred][1])

                if sample is not None:
                    if sample['label'] == pred:
                        st.success('Prediksi sesuai dengan label asli.')
                    else:
                        st.error(f"Prediksi tidak sesuai. Label asli: {pretty(sample['label'])}. Contoh ini sengaja "
                                 'tetap ditampilkan karena model memang bisa salah, termasuk saat confidence-nya tinggi.')

                if conf < LOW_CONF or margin < LOW_MARGIN:
                    st.warning(f'Model kurang yakin (confidence {conf * 100:.0f}%, selisih dengan kelas kedua '
                               f'{margin * 100:.0f} poin persentase). Anggap hasil ini petunjuk yang lemah.')

                st.markdown('**Probabilitas tiap kelas**')
                for i in order:
                    c1, c2 = st.columns([1.2, 3])
                    c1.write(pretty(CLASSES[i]))
                    c2.progress(float(probs[i]), text=f'{probs[i] * 100:.1f}%')

                st.markdown('**Grad-CAM: bagian gambar yang paling memengaruhi prediksi**')
                target = st.selectbox('Kelas yang dijelaskan', CLASSES, index=int(top), format_func=pretty)
                t_idx = CLASSES.index(target)
                if t_idx != top:
                    _, cam, _, _ = predict_with_gradcam(model, x, target=t_idx)
                g1, g2 = st.columns(2)
                g1.image(img224, caption='Setelah preprocessing (crop dan resize 224)', width='stretch')
                g2.image(overlay_cam(img224, cam), caption=f'Grad-CAM untuk {pretty(target)} (merah = pengaruh terbesar)',
                         width='stretch')
                outside = cam_outside_ratio(img224, cam)
                st.caption(f'Atensi di luar area retina: {outside * 100:.1f}%.')
                if outside > HIGH_OUTSIDE:
                    st.info('Sebagian besar perhatian model jatuh di luar retina (background atau border). Prediksi '
                            'mungkin ikut dipengaruhi bentuk dan ukuran gambar, bukan hanya tanda penyakit. '
                            'Ini indikasi shortcut learning.')

            with st.expander('Detail pemeriksaan input'):
                st.markdown(
                    f"- Porsi sudut gelap: **{gate['corner'] * 100:.0f}%** (minimal {gate['corner_threshold'] * 100:.0f}%) "
                    f"{'lolos' if gate['corner_ok'] else 'tidak lolos'}\n"
                    + (f"- Jarak Mahalanobis fitur: **{gate['maha']:.0f}** (maksimal {gate['maha_threshold']:.0f}) "
                       f"{'lolos' if gate['maha_ok'] else 'tidak lolos'}\n" if gate['maha'] is not None
                       else '- Jarak Mahalanobis: belum aktif (`ood_stats.npz` belum ada)\n')
                    + f'- Waktu preprocessing, prediksi, Grad-CAM, dan pemeriksaan: {infer_ms:.0f} ms di CPU')

            if sample is not None:
                st.caption(f"Sumber contoh: {sample['source']}, file asli `{sample['original_file']}` "
                           f"(lisensi {sample['license']}).")

    with st.expander('Cara gambar diproses sebelum masuk model'):
        st.markdown(
            '1. Border hitam di sekeliling fundus dipotong (piksel dengan nilai maksimum 10 atau kurang dianggap '
            'background).\n'
            '2. Gambar diberi padding menjadi persegi, lalu di-resize ke 256 x 256 dan 224 x 224.\n'
            '3. Nilai piksel dinormalisasi dengan mean dan std ImageNet, lalu masuk ke EfficientNet-B0.\n\n'
            'Langkahnya sama persis dengan saat training, jadi hasil di app ini konsisten dengan hasil evaluasi di '
            'notebook.')

# ============================================================================ tab hasil
with tab_res:
    st.subheader('Hasil eksperimen')
    st.write('Semua angka adalah macro-F1 pada test set, rata-rata dari 3 seed (42, 123, 2024) dengan standar deviasi.')

    k1, k2, k3 = st.columns(3)
    k1.metric('Single-site (satu dataset saja)', '0.52', help='Rata-rata macro-F1 per site dari tiga model single-site.')
    k2.metric('Federated Learning', '0.76 sampai 0.79',
              help='FedAvg dan FedProx 30 round, serta FedAvg sampai konvergen.')
    k3.metric('Pooled (model di app ini)', '0.89', help='Semua data digabung untuk training.')

    st.markdown('#### 1. Arsitektur terbaik di Dataset A')
    t01 = read_csv(OUT / '01_datasetA_centralized' / 'results' / 'summary_mean_std.csv')
    if t01 is not None:
        names = {'E1_scratch': 'E1: CNN scratch', 'E2_effb0_frozen': 'E2: EfficientNet-B0, backbone frozen',
                 'E3_effb0_ft': 'E3: EfficientNet-B0, fine-tune penuh',
                 'E4_effb0_ft_noaug': 'E4: E3 tanpa augmentation', 'E5_effb0_ft_cw': 'E5: E3 dengan class weight'}
        t = t01[['exp', 'val_macro_f1', 'test_acc', 'test_macro_f1', 'test_auc_ovr']].copy()
        t['exp'] = t['exp'].map(lambda e: names.get(e, e))
        t.columns = ['Eksperimen', 'Val macro-F1', 'Test accuracy', 'Test macro-F1', 'Test ROC-AUC']
        st.dataframe(t, hide_index=True, width='stretch')
    st.caption('Fine-tune penuh EfficientNet-B0 (E3) jauh mengungguli CNN scratch. Augmentation dan class weight '
               'hampir tidak mengubah hasil, jadi E3 dipakai sebagai setting standar di eksperimen berikutnya.')

    st.markdown('#### 2. Model satu dataset gagal di dataset lain')
    z = read_csv(OUT / '02_prepare_ABC_dedup_split' / 'results' / 'zero_shot_modelA_per_site.csv')
    if z is not None:
        zz = z[['site', 'n_test', 'acc', 'macro_f1_present']].copy()
        zz.columns = ['Dites di dataset', 'Jumlah gambar test', 'Accuracy', 'Macro-F1']
        st.dataframe(zz.round(3), hide_index=True, width='stretch')
    st.caption('Model terbaik dari Dataset A turun ke macro-F1 sekitar 0.3 di dataset B dan C. Di dataset B, '
               '88% gambar diprediksi sebagai diabetic retinopathy.')

    st.markdown('#### 3. Single-site, Federated Learning, dan Pooled')
    t05 = read_csv(OUT / '05_fl_convergence' / 'results' / 'summary_all_settings_incl_04.csv')
    if t05 is not None:
        label = {'single_A': 'Single-site A', 'single_B': 'Single-site B', 'single_C': 'Single-site C',
                 'pooled': 'Pooled A+B+C (model di app ini)', 'fedavg': 'FedAvg, 30 round',
                 'fedprox': 'FedProx, 30 round', 'fedavg_long': 'FedAvg sampai konvergen'}
        t = t05.rename(columns={t05.columns[0]: 'setting'}).copy()
        t['setting'] = t['setting'].map(lambda s: label.get(s, s))
        t = t.rename(columns={'setting': 'Training', 'A_macro_f1': 'Test A', 'B_macro_f1': 'Test B',
                              'C_macro_f1': 'Test C', 'mean_per_site': 'Rata-rata per site',
                              'pooled_test_f1': 'Test gabungan', 'A_recall_cataract': 'Recall cataract (A)',
                              'gap_closed': 'Gap closed'})
        st.dataframe(t.fillna(''), hide_index=True, width='stretch')
        st.caption('Gap closed = seberapa besar selisih single-site ke pooled yang berhasil ditutup. '
                   '0% berarti tidak lebih baik dari single-site, 100% berarti setara pooled.')
    show_figure(OUT / '05_fl_convergence' / 'figures' / 'all_settings_incl_04.png',
                'Rata-rata macro-F1 per site untuk tiap cara training', width=820)
    st.markdown(
        '- Model single-site hanya bagus di dataset sendiri.\n'
        '- Pooled paling baik di semua dataset, dan karena itu dipakai di app ini.\n'
        '- Federated Learning menutup sekitar 64 sampai 72% selisih tanpa memindahkan data antar site. Harganya: '
        'site kecil (B) dan kelas yang hanya ada di satu site (cataract) hasilnya turun.')

    with st.expander('Figure lainnya'):
        c1, c2 = st.columns(2)
        with c1:
            show_figure(OUT / '03_singlesite_vs_pooled' / 'figures' / 'cross_site_macro_f1_heatmap.png',
                        'Macro-F1 lintas site (baris: data training, kolom: data test)')
            show_figure(OUT / '01_datasetA_centralized' / 'figures' / 'gradcam_correct.png',
                        'Contoh Grad-CAM pada prediksi yang benar (Dataset A)')
        with c2:
            show_figure(OUT / '02_prepare_ABC_dedup_split' / 'figures' / 'zero_shot_confusion_matrices.png',
                        'Confusion matrix model A di dataset B dan C')
            show_figure(OUT / '05_fl_convergence' / 'figures' / 'convergence_val_curves.png',
                        'Kurva validasi FedAvg sampai konvergen')

# ============================================================================ tab tentang
with tab_about:
    st.subheader('Tentang model')
    st.markdown(f"""
**Tugas.** Mengklasifikasikan citra fundus retina ke empat kelas: {', '.join(pretty(c) for c in CLASSES)}.

**Model.** EfficientNet-B0 (pretrained ImageNet) yang di-fine-tune penuh, dilatih pooled dari gabungan tiga dataset.
Checkpoint `{meta.get('tag', '-')}`, val macro-F1 rata-rata per site {meta.get('val_score', float('nan')):.3f},
test macro-F1 rata-rata per site {meta.get('test_mean_per_site_f1', float('nan')):.3f}.

**Dataset**

| Site | Dataset | Kelas | Lisensi |
|---|---|---|---|
| A | Eye Diseases Classification (Kaggle) | 4 kelas | ODbL |
| B | MuReD (Mendeley Data) | DR, glaucoma (proxy dari optic disc cupping), normal | CC BY 4.0 |
| C | Eye Disease Image Dataset, Faridpur (Mendeley Data) | DR, glaucoma, normal | CC BY 4.0 |

**Keterbatasan**
- Model hanya mengenal empat kelas di atas. Penyakit lain, misalnya AMD atau myopia, tetap akan dimasukkan ke
  salah satu dari empat kelas itu.
- Cataract hanya ada di Dataset A. Di dataset itu resolusi dan format file berkorelasi dengan kelas, jadi model
  mungkin mengenali sumber gambar, bukan penyakitnya.
- Glaucoma di Dataset B memakai label optic disc cupping sebagai proxy.
- Performa pada kamera atau rumah sakit yang tidak ada di data training belum diuji.
- Pemeriksaan input (sudut gelap dan jarak fitur Mahalanobis) menolak gambar yang kemungkinan bukan fundus, tapi tidak
  sempurna: gambar non-fundus berlatar gelap bisa lolos, dan fundus yang di-crop rapat bisa tertolak.
- Gambar yang kamu upload hanya diproses di memori untuk prediksi. App tidak menyimpannya.

Kode, notebook, dan hasil lengkap ada di repository GitHub project ini.
""")
