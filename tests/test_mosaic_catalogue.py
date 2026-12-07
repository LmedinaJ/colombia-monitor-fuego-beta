import unittest

import support
from s2gcs.mosaic_catalogue import BANDS, mosaic_months, monthly_mosaics, mosaic_bands, mosaic_grid, mosaic_problems

BASE = "base/path/MINNBR"


def put_cog(client, month, bands=BANDS):
    for band in bands:
        client.bucket("bucket").blob(f"{BASE}/{month}/COG/image_colombia_fire_sentinel2_minnbr_{band}_{month}_cog.tif"
                                     ).upload_from_string(b"x" * 10)


def put(client, name):
    client.bucket("bucket").blob(f"{BASE}/{name}").upload_from_string(b"x" * 10)


class MosaicCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        put_cog(self.client, "2025_12")
        put_cog(self.client, "2026_01")
        put_cog(self.client, "2026_02", bands=BANDS[:5])
        put(self.client, "2026_03/CHUNKS/image_colombia_fire_sentinel2_minnbr_green_2026_03_0000000000-0000000000.tif")
        put(self.client, "2026_01/_month_tiles/manifest_17NRG.json")
        put(self.client, "otra_cosa/COG/x.tif")
        rows = monthly_mosaics(self.client, support.GCS_ROOT)
        self.status = mosaic_months(rows, through="2026-05")

    def test_states_by_month_with_gaps_up_to_through(self):
        self.assertEqual([(s["month"], s["state"]) for s in self.status],
                         [("2025-12", "completo"), ("2026-01", "completo"), ("2026-02", "parcial"),
                          ("2026-03", "sin COG"), ("2026-04", "falta"), ("2026-05", "falta")])

    def test_missing_bands_and_other_folders(self):
        by_month = {s["month"]: s for s in self.status}
        self.assertEqual(by_month["2026-02"]["missing_bands"], ["swir2", "dayOfYear"])
        self.assertEqual(list(by_month["2026-01"]["others"]), ["_month_tiles"])
        self.assertEqual(by_month["2026-01"]["cog_gb"], 0.0)   # 70 bytes

    def test_grid_crosses_years_and_months(self):
        grid = mosaic_grid(self.status)
        self.assertEqual(list(grid.index), ["2025", "2026"])
        self.assertEqual(grid.loc["2025", "12"], "✓")
        self.assertEqual((grid.loc["2026", "02"], grid.loc["2026", "03"], grid.loc["2026", "04"]), ("~", "chunks", "—"))
        self.assertEqual(grid.loc["2025", "01"], "")

    def test_problems_list_what_is_not_complete_or_has_leftovers(self):
        problems = mosaic_problems(self.status)
        self.assertEqual(list(problems["mes"]), ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"])

    def test_bands_found_in_the_cog_folders(self):
        put(self.client, f"2026_01/COG/image_colombia_fire_sentinel2_minnbr_ndvi_2026_01_cog.tif")
        bands = mosaic_bands(monthly_mosaics(self.client, support.GCS_ROOT))
        by_band = {row["banda"]: row for _, row in bands.iterrows()}
        self.assertEqual(list(bands["banda"]), [*BANDS, "ndvi"])
        self.assertEqual((by_band["blue"]["meses"], by_band["swir2"]["meses"]), (3, 2))
        self.assertEqual((by_band["ndvi"]["esperada"], by_band["red"]["primero"]), ("no", "2025-12"))

    def test_empty_bucket(self):
        self.assertEqual(mosaic_months(monthly_mosaics(support.FakeClient(), support.GCS_ROOT)), [])


if __name__ == "__main__":
    unittest.main()
