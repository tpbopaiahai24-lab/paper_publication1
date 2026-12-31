"""BUS-BRA (breast ultrasound, Brazil) -> one small file. Turns every image into numbers with a network pretrained on ordinary photographs (never tuned on BUS-BRA).

Google Colab (easiest): open BUSBRA_extract_Colab.ipynb and run the cells. On your own computer:
  pip install tensorflow pandas pillow
  python busbra_extract.py --zip BUSBRA.zip             # file from https://zenodo.org/records/8231412 (134 MB, CC BY 4.0)
Output: busbra_features.npz (a few MB).
"""
import argparse, os, re, zipfile
import numpy as np

SIZE, NET = 224, "EfficientNetB0"


def shape_numbers(m, im):
    """Fourteen plain measurements of the outlined lesion: size, form, brightness inside and just outside."""
    h, w = m.shape; r, c = np.where(m)
    if len(r) < 10: return np.full(14, np.nan, "float32")
    area = len(r); H, W = r.max() - r.min() + 1, c.max() - c.min() + 1; ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([r, c]))))[::-1]
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)); per = edge.sum(); pad = max(4, int(.15 * max(H, W)))
    box = np.zeros_like(m); box[max(0, r.min() - pad):r.max() + pad + 1, max(0, c.min() - pad):c.max() + pad + 1] = True; ring = box & ~m; below = box & ~m & (np.arange(h)[:, None] > r.max())
    a, b = im[m], im[ring] if ring.any() else im[m]; u = im[below] if below.any() else b
    return np.array([area / (h * w), H / W, area / (H * W), per ** 2 / (4 * np.pi * area), np.sqrt(max(ev[1], 0) / max(ev[0], 1e-9)), r.mean() / h, a.mean(), a.std(), b.mean(), b.std(), a.mean() - b.mean(), u.mean() - b.mean(), np.percentile(a, 90) - np.percentile(a, 10), im.mean()], "float32")


def square(im):
    import tensorflow as tf
    n = max(im.shape); p = np.zeros((n, n), "float32"); p[: im.shape[0], : im.shape[1]] = im
    return np.repeat(tf.image.resize(p[..., None], (SIZE, SIZE), antialias=True).numpy(), 3, -1) * 255.0


def main(argv=None, weights="imagenet"):
    import io, pandas as pd, tensorflow as tf
    from PIL import Image
    p = argparse.ArgumentParser(); p.add_argument("--zip", default="BUSBRA.zip"); p.add_argument("--out", default="busbra_features.npz"); p.add_argument("--net", default=NET); p.add_argument("--weights", default=weights, help="imagenet, or a weights file without the top layer"); a = p.parse_args(argv)
    z = zipfile.ZipFile(a.zip); names = [n for n in z.namelist() if "__MACOSX" not in n]; table = next(n for n in names if n.lower().endswith("bus_data.csv")); t = pd.read_csv(io.BytesIO(z.read(table))); print("Table:", t.shape, list(t.columns))
    key = lambda n: re.sub(r"^(bus|mask)_", "", os.path.splitext(os.path.basename(n))[0].lower())
    png = [n for n in names if n.lower().endswith(".png")]; img = {key(n): n for n in png if os.path.basename(n).lower().startswith("bus_")}; msk = {key(n): n for n in png if os.path.basename(n).lower().startswith("mask_")}
    read = lambda n: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"), "float32") / 255
    idc = next(c for c in t.columns if c.lower() == "id"); net = getattr(tf.keras.applications, a.net)(include_top=False, pooling="avg", weights=a.weights, input_shape=(SIZE, SIZE, 3)); prep = tf.keras.applications.resnet50.preprocess_input if a.net == "ResNet50" else (lambda x: x); keep, P, D, buf = [], [], [], []
    def flush():
        if buf: D.append(net.predict(prep(np.stack(buf)), verbose=0).astype("float16")); buf.clear()
    for i, v in enumerate(t[idc].astype(str)):
        k = key(v)
        if k not in img or k not in msk: print("missing:", v); continue
        im = read(img[k]); m = read(msk[k]) > .5
        if m.shape != im.shape or not m.any(): print("outline not usable:", v); continue
        r, c = np.where(m); q = int(.15 * max(np.ptp(r), np.ptp(c))) + 4; buf.append(square(im[max(0, r.min() - q):r.max() + q + 1, max(0, c.min() - q):c.max() + q + 1])); P.append(shape_numbers(m, im)); keep.append(i)
        if len(buf) == 64: flush(); print(len(keep), "images", flush=True)
    flush(); t = t.iloc[keep].astype(str)
    np.savez_compressed(a.out, deep=np.concatenate(D), plain=np.stack(P), table=t.to_numpy(str), columns=np.array(list(t.columns), str), info=np.array([a.net, str(SIZE), os.path.basename(str(a.weights))]))
    print("Saved", a.out, f"{os.path.getsize(a.out) / 1e6:.1f} MB,", len(t), "images. Upload this one file to the chat.")


if __name__ == "__main__": main()
