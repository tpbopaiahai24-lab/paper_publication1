"""CBIS-DDSM tables, the CMMD extraction kit (made-up scans, untrained network) and the hospital template."""
import os, sys, tempfile, unittest
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "data_kit"), os.path.join(ROOT, "experiments")]
from assurance.data import cbis_views, get


class Cbis(unittest.TestCase):
    def test_counts_match_the_official_page(self):
        m, c = cbis_views("mass"), cbis_views("calc")
        self.assertEqual([f[f.official_split == s].patient_id.nunique() for f in (m, c) for s in ("train", "test")], [691, 201, 602, 151])
        self.assertEqual(len(set(m.patient_id) | set(c.patient_id)), 1566); self.assertEqual((len(m), len(c)), (1696, 1872))

    def test_lesions(self):
        d, e = get("cbis-mass"), get("cbis-calc"); self.assertEqual((len(d.y), d.y.sum(), len(e.y), e.y.sum()), (1005, 462, 1045, 381))
        self.assertTrue(np.nanmax(d.X[:, 1]) == 5 and np.nanmin(d.X[:, 1]) == 1); self.assertEqual(set(np.unique(e.X[:, 0][~np.isnan(e.X[:, 0])])), {0., 1.})


class Kits(unittest.TestCase):
    def test_hospital_template(self):
        import study14_hospital as s
        f = pd.read_csv(os.path.join(ROOT, "data", "mammographic_keel.csv"), header=None, names=["birads", "age", "shape", "margin", "density", "malignant"]).sample(160, random_state=1).reset_index(drop=True)
        f["birads"] = f.birads.clip(1, 6); f.insert(0, "patient_code", [f"H{i}" for i in f.index]); f.loc[3, "density"] = np.nan
        with tempfile.TemporaryDirectory() as t:
            f.to_csv(t + "/h.csv", index=False); old = os.getcwd(); os.chdir(ROOT)
            try: r = s.run(t + "/h.csv")
            finally: os.chdir(old)
        self.assertEqual(len(r), 18); self.assertTrue(r.sensitivity.between(0, 1).all())

    def test_cmmd_kit_end_to_end(self):
        try:
            import pydicom, tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("pydicom or TensorFlow is not installed")
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.sequence import Sequence
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        import cmmd_extract as c, study13_cmmd as s
        r = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as t:
            os.mkdir(t + "/dcm"); rows = []
            for i in range(80):
                pid = f"D1-{i + 1:04d}"; two = f"D2-{i + 1:04d}" if i % 10 == 0 else None; mal = i % 2
                rows.append(dict(ID1=pid, ID2=two, LeftRight="L", Age=40 + i % 30, number=2, abnormality=["mass", "calcification", "both"][i % 3], classification="Malignant" if mal else "Benign"))
                for name in ("cranio-caudal", "medio-lateral oblique"):
                    a = np.zeros((200, 150), "uint16"); a[40:160, :90] = 300 + r.integers(0, 200, (120, 90)); a[70:100, 30:60] += 500 * mal; a[2:8, 130:145] = 900
                    d = Dataset(); d.file_meta = FileMetaDataset(); d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian; d.SOPClassUID = d.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
                    d.SOPInstanceUID = d.file_meta.MediaStorageSOPInstanceUID = generate_uid(); d.PatientID = two or pid; d.ImageLaterality = "L"; q = Dataset(); q.CodeMeaning = name; d.ViewCodeSequence = Sequence([q])
                    d.Rows, d.Columns = a.shape; d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation, d.SamplesPerPixel = 16, 12, 11, 0, 1; d.PhotometricInterpretation = "MONOCHROME2"; d.PixelData = a.tobytes()
                    d.save_as(f"{t}/dcm/{pid}_{name[:3]}.dcm", enforce_file_format=True)
            open(t + "/dcm/broken.dcm", "wb").write(b"x"); pd.DataFrame(rows).to_excel(t + "/clin.xlsx", index=False); old, c.SIZE = c.SIZE, 64
            try: c.main(["--dicom", t + "/dcm", "--clinical", t + "/clin.xlsx", "--out", t + "/f.npz", "--parts", t + "/p"], weights=None)
            finally: c.SIZE = old
            X, y, g, info = s.load(t + "/f.npz"); self.assertEqual((X.shape, int(y.sum()), len(set(g))), ((80, 1293), 40, 80))
            a, m = c.crop_breast(np.pad(np.ones((50, 30)), ((10, 10), (0, 40)))); self.assertEqual(a.shape, (50, 30))
            f = pd.DataFrame(s.one(X, y, g, info, "LR", 0)); self.assertEqual(len(f), 9); self.assertGreater(f.auc.min(), .9)

    def test_busbra_file_has_published_counts(self):
        import experiments.study17_busbra as s
        X, y, g = s.load("data/busbra_features.npz"); P, L, u = s.patients(X, y, g); self.assertEqual((len(y), int(y.sum()), len(u), int(L.sum())), (1875, 607, 1064, 342)); self.assertTrue(np.isfinite(X).all())

    def test_busbra_kit_end_to_end(self):
        try:
            import tensorflow  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("TensorFlow or Pillow is not installed")
        import io, zipfile
        import busbra_extract as b, study17_busbra as s
        r = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as t:
            rows = []; z = zipfile.ZipFile(t + "/BUSBRA.zip", "w")
            def add(name, a): q = io.BytesIO(); Image.fromarray(a).save(q, "PNG"); z.writestr(name, q.getvalue())
            for i in range(110):
                mal = i % 2
                for side in ("l", "r")[: 1 + (i % 4 > 0)]:
                    m = np.zeros((90, 120), "uint8"); h, w = (40, 24) if mal else (22, 46); m[25:25 + h, 30:30 + w] = 255; a = r.integers(60, 200, m.shape).astype("uint8"); a[m > 0] //= 3
                    k = f"{i + 1:04d}-{side}"; add(f"BUSBRA/Images/bus_{k}.png", a); add(f"BUSBRA/Masks/mask_{k}.png", m); rows.append(dict(ID="bus_" + k, Case=i + 1, Histology="x", Pathology="malignant" if mal else "benign", BIRADS=4, Device=["A 7 @10MHz", "B"][i % 3 == 0]))
            z.writestr("BUSBRA/bus_data.csv", pd.DataFrame(rows).to_csv(index=False)); z.close(); b.main(["--zip", t + "/BUSBRA.zip", "--out", t + "/f.npz"], weights=None)
            X, y, g = s.load(t + "/f.npz"); self.assertEqual((len(y), len(set(g))), (len(rows), 110)); P, L, u = s.patients(X, y, g); self.assertEqual(int(L.sum()), 55)
            f = pd.DataFrame(s.one(P, L, "LR", 0)); self.assertEqual(len(f), 15); self.assertGreater(f.auc.min(), .9)
            with self.subTest("images"): s.images(X, y, g, 0, B=3, sizes=(10,))
            q = s.table(t + "/f.npz").loc[u]; self.assertEqual(set(q.device), {"A 7", "B"}); self.assertEqual(len(s.scanner(P, L, q.device.to_numpy(), "B", "LR", 0)), 6)


if __name__ == "__main__":
    unittest.main()
