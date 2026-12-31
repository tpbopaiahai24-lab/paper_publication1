"""CMMD -> one small file. Turns every mammogram into numbers with a network pretrained on ordinary photographs (never tuned on CMMD).

Google Colab (easiest): open CMMD_extract_Colab.ipynb and run the cells. On your own computer:
  pip install tensorflow pydicom openpyxl pandas scipy tcia-utils
  python cmmd_extract.py --download                     # downloads in small batches and deletes each batch after use
  python cmmd_extract.py --dicom path/to/CMMD           # if you already have the DICOM files
Output: cmmd_features.npz (about 10 to 15 MB). It can be stopped and started again; finished batches are kept in cmmd_parts/.
"""
import argparse, glob, os, shutil, sys
import numpy as np

SIZE, NET = 448, "EfficientNetB0"


def load_image(ds):
    a = ds.pixel_array.astype("float32")
    if a.ndim == 3: a = a[0]
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1": a = a.max() - a
    lo, hi = a.min(), np.percentile(a, 99.8); return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def crop_breast(a):
    """Largest bright region, so that labels and empty background are removed. Returns the crop and its mask."""
    from scipy import ndimage
    m = ndimage.binary_opening(a > .06, iterations=2); lab, n = ndimage.label(m)
    if n == 0: return a, np.ones(a.shape, bool)
    k = 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))); m = lab == k; r, c = np.where(m)
    s = slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1); return a[s] * m[s], m[s]


def simple(a, m):
    """Twelve plain measurements: size, brightness and share of bright (dense) tissue."""
    v = a[m]; q = np.percentile(v, [5, 25, 50, 75, 95]); gy, gx = np.gradient(a); g = np.hypot(gx, gy)[m]
    return np.array([m.sum() / 1e6, m.shape[0] / m.shape[1], v.mean(), v.std(), *q, (v > .5).mean(), g.mean(), g.std()], "float32")


def to_input(a):
    import tensorflow as tf
    n = max(a.shape); p = np.zeros((n, n), "float32"); p[: a.shape[0], : a.shape[1]] = a
    x = tf.image.resize(p[..., None], (SIZE, SIZE), antialias=True).numpy(); return np.repeat(x, 3, -1) * 255.0


def side_view(ds):
    side = str(getattr(ds, "ImageLaterality", "") or getattr(ds, "Laterality", "")).upper()[:1]; view = str(getattr(ds, "ViewPosition", "")).upper()
    if not view and getattr(ds, "ViewCodeSequence", None):
        t = str(ds.ViewCodeSequence[0].CodeMeaning).lower(); view = "CC" if "caudal" in t and "oblique" not in t else "MLO" if "oblique" in t else t
    return side, view


def network(weights="imagenet"):
    import tensorflow as tf
    return getattr(tf.keras.applications, NET)(include_top=False, pooling="avg", weights=weights, input_shape=(SIZE, SIZE, 3))


def extract(files, net):
    import pydicom
    X, F, meta, bad = [], [], [], []
    for f in files:
        try:
            ds = pydicom.dcmread(f); a, m = crop_breast(load_image(ds)); side, view = side_view(ds)
            X.append(to_input(a)); F.append(simple(a, m)); meta.append((str(ds.PatientID), side, view, str(ds.SOPInstanceUID)))
        except Exception as e: bad.append((os.path.basename(f), str(e)[:80]))
    if not X: return None, bad
    Z = np.concatenate([net.predict(np.stack(X[i:i + 16]), verbose=0) for i in range(0, len(X), 16)])
    return dict(deep=Z.astype("float16"), simple=np.stack(F), meta=np.array(meta)), bad


def clinical(path):
    import pandas as pd
    if not os.path.exists(path):
        import urllib.request
        q = urllib.request.Request("https://www.cancerimagingarchive.net/wp-content/uploads/CMMD_clinicaldata_revision.xlsx", headers={"User-Agent": "Mozilla/5.0"}); open(path, "wb").write(urllib.request.urlopen(q).read())
    f = pd.read_excel(path); print("Clinical table:", f.shape, list(f.columns)); return f


def main(argv=None, weights="imagenet"):
    p = argparse.ArgumentParser(); p.add_argument("--dicom"); p.add_argument("--download", action="store_true"); p.add_argument("--clinical", default="CMMD_clinicaldata_revision.xlsx")
    p.add_argument("--out", default="cmmd_features.npz"); p.add_argument("--parts", default="cmmd_parts"); p.add_argument("--batch", type=int, default=40); a = p.parse_args(argv)
    if bool(a.dicom) == a.download: p.error("choose --download or --dicom FOLDER")
    os.makedirs(a.parts, exist_ok=True); clin = clinical(a.clinical); net = network(weights); bad = []
    if a.dicom:
        jobs = sorted(f for f in glob.glob(os.path.join(a.dicom, "**", "*"), recursive=True) if os.path.isfile(f) and f.lower().endswith((".dcm", ".dicom")))
        if not jobs: sys.exit("No .dcm files found in " + a.dicom)
    else:
        from tcia_utils import nbia
        jobs = sorted(s["SeriesInstanceUID"] for s in nbia.getSeries(collection="CMMD"))
    print(len(jobs), "files" if a.dicom else "series")
    for i in range(0, len(jobs), a.batch):
        part = os.path.join(a.parts, f"part_{i:06d}.npz")
        if os.path.exists(part): continue
        if a.dicom: files, tmp = jobs[i:i + a.batch], None
        else:
            tmp = "cmmd_tmp"; shutil.rmtree(tmp, ignore_errors=True); nbia.downloadSeries(jobs[i:i + a.batch], path=tmp, input_type="list"); files = sorted(glob.glob(tmp + "/**/*.dcm", recursive=True))
        d, b = extract(files, net); bad += b
        if d: np.savez_compressed(part + ".tmp.npz", **d); os.replace(part + ".tmp.npz", part)
        if tmp: shutil.rmtree(tmp, ignore_errors=True)
        print(f"{min(i + a.batch, len(jobs))}/{len(jobs)} done, {len(bad)} unreadable", flush=True)
    P = [np.load(f) for f in sorted(glob.glob(a.parts + "/part_*.npz")) if not f.endswith(".tmp.npz")]
    np.savez_compressed(a.out, deep=np.concatenate([q["deep"] for q in P]), simple=np.concatenate([q["simple"] for q in P]), meta=np.concatenate([q["meta"] for q in P]),
                        clinical=clin.astype(str).to_numpy(str), clinical_columns=np.array(list(clin.columns), str), info=np.array([NET, str(SIZE), str(weights), str(len(bad))]))
    z = np.load(a.out); print("Saved", a.out, f"{os.path.getsize(a.out) / 1e6:.1f} MB;", len(z["meta"]), "images from", len(set(z["meta"][:, 0])), "patients;", len(bad), "unreadable"); print("Upload this one file to the chat.")


if __name__ == "__main__": main()
