"""Uji pembaca dengan berkas sementara. Tidak mengukur hasil eksperimen UAS."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from run_features import inspect_package


class TestSchema(unittest.TestCase):
    def test_folder_and_zip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "contoh"
            folder.mkdir()
            (folder / "fitur.csv").write_text('a;b\nx;"teks; panjang"\n', encoding="utf-8-sig")
            pq.write_table(pa.table({"x": [1, 2]}), folder / "t.parquet")
            archive = root / "contoh.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for file in sorted(folder.iterdir()):
                    z.write(file, file.name)
            report = {"kendala": []}
            inspect_package(folder, "folder", report)
            inspect_package(archive, "zip", report)
            self.assertEqual(report["kendala"], [])
            self.assertEqual(report["folder"], report["zip"])
            self.assertEqual(report["zip"]["kamus"][0]["isi"], [["x", "teks; panjang"]])
            self.assertEqual(report["zip"]["berkas"][1]["baris_parquet"], 2)
            inspect_package(archive, "fraud", report)
            self.assertEqual(len(report["kendala"]), 1)
            self.assertIn("1 Parquet, 2 baris", report["kendala"][0])

    def test_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            report = {"kendala": []}
            inspect_package(Path(temp) / "absent.zip", "fraud", report)
            self.assertTrue(report["kendala"])
            self.assertFalse(report["fraud"]["skema"])

    def test_bad_header_and_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "a.csv").write_text("a,a\n1,2\n")
            (folder / "b.csv").write_text("a,b\n" + "1,2\n" * 1100)
            report = {"kendala": []}
            inspect_package(folder, "segmentasi", report)
            self.assertEqual(len(report["kendala"]), 1)
            self.assertIn("a.csv", report["kendala"][0])
            self.assertEqual(report["segmentasi"]["berkas"][1]["baris_dibaca"], 1024)


if __name__ == "__main__":
    unittest.main()
