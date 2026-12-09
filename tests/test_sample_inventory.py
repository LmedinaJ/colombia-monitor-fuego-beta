import tempfile
import unittest
from pathlib import Path

try:
    import pandas as pd
    HAVE = True
except ImportError:
    HAVE = False

from s2gcs import sample_inventory as inv


def write(folder, name, fire, window=0.5, year=0.5, extra=None):
    frame = pd.DataFrame(dict(fire=fire, NDVI_12m_pre=[window] * len(fire), NBR_min_anterior=[year] * len(fire),
                              scale_m=10, **(extra or {})))
    frame.to_csv(Path(folder) / name, index=False)


class FakeEE:
    class data:
        @staticmethod
        def listAssets(params):
            folder = params["parent"]
            names = ["samples_minnbr_0001_20261112_r01_arco_2025_02", "samples_minnbr_0004_20261130_r01_arco_2025_02",
                     "samples_minnbr_0001_20261112_r23_magdalena_2025_09", "otra_cosa"]
            return {"assets": [{"id": f"{folder}/{n}", "type": "TABLE"} for n in names] + [{"id": f"{folder}/sub", "type": "FOLDER"}]}


@unittest.skipUnless(HAVE, "requiere pandas")
class SampleInventoryTests(unittest.TestCase):
    def test_drive_counts_rows_classes_and_missing_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "samples_minnbr_0001_20261112_r01_arco_2025_02.csv", [1, 1, 0, 0, 0])
            write(tmp, "samples_minnbr_0004_20261130_r01_arco_2025_02.csv", [0, 0], window=-9999, year=-9999)
            write(tmp, "samples_minnbr_0001_20261112_r23_magdalena_2025_09.csv", [1, 0])
            (Path(tmp) / "otro.csv").write_text("a,b\n1,2\n")
            table = inv.drive_inventory(tmp)
        self.assertEqual(list(table["region"]), [1, 1, 23])
        first = table.iloc[0]
        self.assertEqual((first["filas"], first["fuego"], first["no_fuego"], first["pct_fuego"]), (5, 2, 3, 40.0))
        self.assertEqual((first["sin_dato_12m"], first["sin_dato_anterior"]), (0.0, 0.0))
        self.assertEqual(table.iloc[1]["sin_dato_12m"], 100.0)
        self.assertEqual(list(table["ultimo"]), [False, True, True])       # el set 0004 (más nuevo) de r01 febrero

    def test_a_csv_without_the_year_column_counts_as_all_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame(dict(fire=[1, 0], NDVI_12m_pre=[0.4, 0.5])).to_csv(
                Path(tmp) / "samples_minnbr_0001_20261112_r01_arco_2025_02.csv", index=False)
            self.assertEqual(inv.drive_inventory(tmp).iloc[0]["sin_dato_anterior"], 100.0)

    def test_gee_inventory_reads_names_only(self):
        table = inv.gee_inventory(FakeEE, "projects/x/SAMPLES_DELTAS")
        self.assertEqual(list(zip(table["region"], table["mes"], table["set"])), [(1, "2025-02", "0001"), (1, "2025-02", "0004"),
                                                                                    (23, "2025-09", "0001")])
        self.assertEqual(list(table["ultimo"]), [False, True, True])

    def test_por_region_uses_the_latest_set_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "samples_minnbr_0001_20261112_r01_arco_2025_02.csv", [1, 0, 0])
            write(tmp, "samples_minnbr_0004_20261130_r01_arco_2025_02.csv", [0, 0])
            write(tmp, "samples_minnbr_0001_20261112_r01_arco_2025_04.csv", [1, 0])
            table = inv.drive_inventory(tmp)
        latest = inv.por_region(table, solo_ultimo=True)
        self.assertEqual(latest.iloc[0]["tablas"], 2)
        self.assertEqual(latest.iloc[0]["meses"], "2025-02, 2025-04")
        self.assertEqual(latest.iloc[0]["filas"], 4)
        self.assertEqual(inv.por_region(table).iloc[0]["filas"], 7)      # por defecto cuenta todos los sets

    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(inv.drive_inventory(tmp).empty)


if __name__ == "__main__":
    unittest.main()
