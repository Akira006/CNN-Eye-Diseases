"""
Inference + Grad-CAM untuk app.

Preprocessing di sini HARUS identik dengan training (notebook 01-05):
  crop border hitam (threshold 10) -> pad persegi -> resize 256 (bilinear) -> simpan JPG q95 (cache training)
  -> resize 224 -> ToTensor -> Normalize ImageNet
"""
import io
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

CLASS_INFO = {
    'cataract': ('Cataract', 'Lensa mata keruh, sehingga citra fundus tampak buram atau berkabut.'),
    'diabetic_retinopathy': ('Diabetic Retinopathy', 'Pembuluh darah retina rusak akibat diabetes. Di fundus '
                             'terlihat sebagai mikroaneurisma, perdarahan, dan eksudat.'),
    'glaucoma': ('Glaucoma', 'Saraf optik rusak. Di fundus terlihat sebagai cekungan (cupping) optic disc yang '
                 'membesar.'),
    'normal': ('Normal', 'Tidak ada tanda dari ketiga penyakit lain yang dikenali model.'),
}


# ----------------------------------------------------------------------------- model
def load_model(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    classes = ckpt['classes']
    model = torchvision.models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != 'state_dict'}
    return model, meta


# ----------------------------------------------------------------------------- preprocessing
def crop_fundus(img, thr=10, size=256):
    """Identik dengan crop_fundus di notebook training."""
    img = img.convert('RGB')
    arr = np.asarray(img)
    mask = arr.max(axis=2) > thr
    if mask.sum() > 0.05 * mask.size:
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = img.size
    s = max(w, h)
    canvas = Image.new('RGB', (s, s), (0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BILINEAR)


def jpeg_roundtrip(img, quality=95):
    """Training membaca gambar dari cache JPG q95, jadi app meniru langkah yang sama."""
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def preprocess(img, meta):
    cropped = jpeg_roundtrip(crop_fundus(img, meta.get('crop_threshold', 10), meta.get('cache_size', 256)))
    size = meta.get('img_size', 224)
    resized = cropped.resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(meta.get('mean', [0.485, 0.456, 0.406])).view(3, 1, 1)
    std = torch.tensor(meta.get('std', [0.229, 0.224, 0.225])).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0), resized


# ----------------------------------------------------------------------------- input check
def fundus_check(img):
    """
    Heuristik sederhana (bukan model): citra fundus biasanya punya area retina terang yang dominan merah/oranye.
    Mengembalikan daftar peringatan (kosong = lolos).
    """
    warnings = []
    small = np.asarray(img.convert('RGB').resize((128, 128), Image.BILINEAR), dtype=np.float32)
    mask = small.max(axis=2) > 10
    frac = mask.mean()
    if frac < 0.15:
        warnings.append('Gambar hampir seluruhnya gelap.')
        return warnings
    r, g, b = (small[..., c][mask].mean() for c in range(3))
    if not (r > g and r > b * 1.15):
        warnings.append('Warnanya tidak didominasi merah atau oranye seperti citra fundus pada umumnya.')
    sat = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 1][mask].mean()
    if sat < 40:
        warnings.append('Gambarnya hampir grayscale, padahal model dilatih dengan citra fundus berwarna.')
    return warnings


# ----------------------------------------------------------------------------- gerbang non-fundus
DEFAULT_CORNER_THRESHOLD = 0.10   # dipakai kalau ood_stats.npz belum ada; nilai final dikalibrasi di notebook 07


def dark_corner_frac(img):
    """
    Porsi piksel gelap (nilai maks channel <= 20) di 4 sudut 16x16 dari gambar 128x128.
    Citra fundus punya bidang pandang bulat, jadi sudutnya gelap. Foto biasa atau meme hampir tidak punya sudut gelap.
    Identik dengan notebook 07.
    """
    a = np.asarray(img.convert('RGB').resize((128, 128), Image.BILINEAR)).max(axis=2)
    k = 16
    c = np.concatenate([a[:k, :k].ravel(), a[:k, -k:].ravel(), a[-k:, :k].ravel(), a[-k:, -k:].ravel()])
    return float((c <= 20).mean())


def load_ood(path):
    """Statistik Mahalanobis hasil notebook 07 (rata-rata fitur per kelas, matriks presisi, threshold). None kalau belum ada."""
    path = Path(path)
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return {'means': z['class_means'].astype(np.float64), 'precision': z['precision'].astype(np.float64),
            'threshold': float(z['threshold']), 'percentile': float(z['percentile']),
            'corner_threshold': float(z['corner_threshold'])}


def mahalanobis_score(feat, ood):
    """Jarak Mahalanobis (kuadrat) minimum fitur ke rata-rata kelas. Besar = jauh dari data training fundus."""
    f = np.asarray(feat, dtype=np.float64).reshape(1, -1)
    d = [float(((f - m) @ ood['precision'] * (f - m)).sum()) for m in ood['means']]
    return min(d)


def input_gate(img, feat, ood):
    """
    Dua lapis pemeriksaan sebelum prediksi ditampilkan:
      1. sudut gelap (heuristik bentuk citra fundus)
      2. jarak Mahalanobis di ruang fitur model (kalau ood_stats.npz tersedia)
    Mengembalikan dict berisi skor, threshold, dan alasan penolakan.
    """
    corner_thr = ood['corner_threshold'] if ood else DEFAULT_CORNER_THRESHOLD
    corner = dark_corner_frac(img)
    out = {'corner': corner, 'corner_threshold': corner_thr, 'corner_ok': corner >= corner_thr,
           'maha': None, 'maha_threshold': None, 'maha_ok': None, 'reasons': []}
    if not out['corner_ok']:
        out['reasons'].append('Sudut gambar tidak gelap. Citra fundus biasanya berbentuk lingkaran dengan latar hitam di '
                              'sekelilingnya.')
    if ood is not None:
        out['maha'] = mahalanobis_score(feat, ood)
        out['maha_threshold'] = ood['threshold']
        out['maha_ok'] = out['maha'] <= ood['threshold']
        if not out['maha_ok']:
            out['reasons'].append('Fitur gambar ini jauh dari fitur citra fundus yang dipakai saat training.')
    out['accepted'] = not out['reasons']
    return out


# ----------------------------------------------------------------------------- predict + Grad-CAM
def predict_with_gradcam(model, x, target=None):
    """
    Probabilitas semua kelas + Grad-CAM (layer conv terakhir EfficientNet-B0) untuk kelas target,
    plus fitur 1280 dimensi (global average pooling layer yang sama) untuk gerbang non-fundus.
    """
    store = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__('act', o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__('grad', go[0]))
    try:
        model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].detach().numpy()
        t = int(np.argmax(probs)) if target is None else int(target)
        logits[0, t].backward()
        act, grad = store['act'][0], store['grad'][0]           # (C, 7, 7)
        feat = act.detach().mean(dim=(1, 2)).numpy()
        w = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * act).sum(0)).detach().numpy()
    finally:
        h1.remove(); h2.remove()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return probs, cam, t, feat


def overlay_cam(img224, cam, alpha=0.45):
    base = np.asarray(img224, dtype=np.uint8)
    heat = cv2.resize(cam.astype(np.float32), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cv2.addWeighted(base, 1 - alpha, color, alpha, 0))


def cam_outside_ratio(img224, cam):
    """Porsi atensi Grad-CAM yang jatuh di luar area fundus (background hitam). Tinggi = curiga shortcut."""
    base = np.asarray(img224, dtype=np.uint8)
    heat = cv2.resize(cam.astype(np.float32), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, None)
    fundus = base.max(axis=2) > 10
    total = heat.sum()
    return float(heat[~fundus].sum() / total) if total > 0 else 0.0


def list_samples(sample_dir):
    sample_dir = Path(sample_dir)
    meta_path = sample_dir / 'samples.csv'
    if not meta_path.exists():
        return []
    import pandas as pd
    df = pd.read_csv(meta_path)
    df = df[df['file'].apply(lambda f: (sample_dir / f).exists())]
    return df.to_dict('records')
