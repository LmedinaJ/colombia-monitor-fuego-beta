import unittest

import support
from s2gcs.samples import list_samples, parse_sample_name

BASE = "base/samples"
NAME = "samples_0001_colombia_r03_arco_caqueta_putumayo_2024_08.csv"


def put(client, name, size=10):
    blob = client.bucket("bucket").blob(f"{BASE}/{name}")
    blob.upload_from_string(b"x" * size)
    blob.updated = None


class ParseTests(unittest.TestCase):
    def test_fields(self):
        fields = parse_sample_name(NAME)
        self.assertEqual(fields["sample_id"], "0001")
        self.assertEqual(fields["country"], "colombia")
        self.assertEqual(fields["region_id"], "03")
        self.assertEqual(fields["region"], "arco_caqueta_putumayo")
        self.assertEqual((fields["year"], fields["month"]), (2024, 8))

    def test_other_name(self):
        self.assertEqual(parse_sample_name("notes.csv"), {})


class ListTests(unittest.TestCase):
    def test_lists_csv_sorted(self):
        client = support.FakeClient()
        put(client, "samples_0001_colombia_r03_arco_caqueta_putumayo_2024_09.csv")
        put(client, NAME, size=25)
        put(client, "readme.txt")
        put(client, "notes.csv")
        rows = list_samples(client, "gs://bucket/base/samples")
        self.assertEqual([row["file"] for row in rows][:2],
                         [NAME, "samples_0001_colombia_r03_arco_caqueta_putumayo_2024_09.csv"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["size_bytes"], 25)
        self.assertEqual(rows[0]["uri"], f"gs://bucket/{BASE}/{NAME}")


class BrowserTests(unittest.TestCase):
    def rows(self):
        import datetime
        stamp = datetime.datetime(2026, 11, 16, 12, 30)
        names = ["samples_0001_colombia_r01_arco_macarena_caguan_2025_02.csv",
                 "samples_0001_colombia_r03_arco_caqueta_putumayo_2024_08.csv",
                 "samples_0023_colombia_r03_arco_caqueta_putumayo_2025_01.csv", "notes.csv"]
        return [dict(file=n, **parse_sample_name(n), size_bytes=2048, updated=stamp if n != "notes.csv" else None,
                     uri=f"gs://bucket/samples/{n}") for n in names]

    def test_table_has_file_area_and_update_date(self):
        from s2gcs.samples import samples_table
        table = samples_table(self.rows())
        first = table.iloc[0]
        self.assertEqual((first["region"], first["area"], first["updated"]), ("r01", "arco_macarena_caguan",
                                                                              "2026-11-16 12:30"))
        self.assertEqual(table.iloc[3]["updated"], "")

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_menu_filters_by_region_and_year(self):
        from s2gcs.samples import ALL, SamplesBrowser
        browser = SamplesBrowser(self.rows())
        browser.region.value = ALL
        self.assertEqual(len(browser.selected()), 4)
        self.assertEqual(len(browser.usable()), 3)          # notes.csv no tiene región ni mes
        browser.region.value = 3
        self.assertEqual(len(browser.selected()), 2)
        browser.year.value = 2025
        self.assertEqual(browser.table["file"].tolist(), ["samples_0023_colombia_r03_arco_caqueta_putumayo_2025_01.csv"])
        self.assertEqual(browser.region.options[1][0], "r01 arco_macarena_caguan (1)")
        browser.region.value = ALL
        browser.year.value = ALL
        self.assertEqual(len(browser.selected()), 4)

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_starts_on_the_first_region_not_on_all(self):
        from s2gcs.samples import SamplesBrowser
        browser = SamplesBrowser(self.rows())
        self.assertEqual(browser.region.value, 1)
        self.assertEqual({r["region_id"] for r in browser.selected()}, {"01"})
        self.assertEqual(browser.region_id, 1)               # ya hay una tabla elegida
        self.assertEqual(SamplesBrowser([]).region.value, "todas")

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_years_are_only_those_with_samples_in_the_region(self):
        from s2gcs.samples import ALL, SamplesBrowser
        browser = SamplesBrowser(self.rows())
        browser.region.value = ALL
        self.assertEqual([o[1] for o in browser.year.options], [ALL, 2024, 2025])
        browser.region.value = 1
        self.assertEqual([o[1] for o in browser.year.options], [ALL, 2025])
        browser.year.value = 2025
        browser.region.value = 3                              # 2025 también existe aquí: se conserva
        self.assertEqual(browser.year.value, 2025)
        browser.region.value = ALL
        browser.year.value = 2024
        browser.region.value = 1                              # no hay muestras de 2024 en r01: vuelve a todas
        self.assertEqual(browser.year.value, ALL)

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_the_table_is_replaced_not_stacked(self):
        from s2gcs.samples import SamplesBrowser
        browser = SamplesBrowser(self.rows())
        for _ in range(3):
            browser._table()
        browser.region.value = 3
        browser.year.value = 2025
        self.assertEqual(browser.view.value.count("<table"), 1)
        self.assertIn("r03_arco_caqueta_putumayo_2025_01", browser.view.value)
        self.assertNotIn("r01_arco_macarena", browser.view.value)
        self.assertNotIn("NaN", browser.view.value)

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_choosing_all_keeps_the_dropdown_selected(self):
        from s2gcs.samples import ALL, SamplesBrowser
        browser = SamplesBrowser(self.rows())
        browser.region.index = 1
        browser.region.index = 0                            # lo que hace el usuario al elegir "Todas"
        self.assertEqual(browser.region.index, 0)
        self.assertEqual(browser.region.value, ALL)

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_the_choice_gives_region_month_and_paths(self):
        from s2gcs.samples import SamplesBrowser
        browser = SamplesBrowser(self.rows())
        browser.region.value = 3
        self.assertEqual(len(browser.file.options), 2)
        browser.file.value = "gs://bucket/samples/samples_0023_colombia_r03_arco_caqueta_putumayo_2025_01.csv"
        self.assertEqual((browser.region_id, browser.month), (3, "2025-01"))
        self.assertEqual(browser.area, "arco_caqueta_putumayo")
        self.assertTrue(browser.polygons_uri.endswith("r03_arco_caqueta_putumayo_2025_01.csv"))
        self.assertEqual(browser.gee_csv("/content/drive/x/"),
                         "/content/drive/x/samples_minnbr_r03_arco_caqueta_putumayo_2025_01.csv")

    @unittest.skipUnless(__import__("importlib").util.find_spec("ipywidgets"), "requiere ipywidgets")
    def test_the_selection_survives_a_filter_change_and_requires_a_table(self):
        from s2gcs.samples import ALL, SamplesBrowser
        browser = SamplesBrowser([])
        with self.assertRaises(ValueError):
            browser.require()
        browser = SamplesBrowser(self.rows())
        browser.region.value = 1
        chosen = browser.file.value
        browser.year.value = 2025
        self.assertEqual(browser.file.value, chosen)
        browser.year.value = ALL


if __name__ == "__main__":
    unittest.main()
