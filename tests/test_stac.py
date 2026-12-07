import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import support
from s2gcs import stac


def make_item(item_id="item1", product=support.PRODUCT, stamp="2026-01-05T15:41:35.708000Z", **props):
    properties = {"s2:product_uri": product, "datetime": stamp, "platform": "sentinel-2b",
                  "s2:mgrs_tile": "17NRG", "s2:generation_time": "2026-01-05T20:58:50Z"}
    properties.update(props)
    assets = {key: SimpleNamespace(href=f"https://example.com/{key}.tif",
                                   extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
              for key in stac.STAC_BANDS.values()}
    assets["scl"].extra_fields = {}
    return SimpleNamespace(id=item_id, properties=properties, assets=assets, geometry={})


def make_scene():
    return stac.Scene(product_id=support.PRODUCT, acquisition="2026-01-05T15:41:35.708000Z", geometry={},
                      tile="17NRG", source="earth-search", item=None)


class MatchingTests(unittest.TestCase):
    def test_exact_product_wins(self):
        exact = make_item("exact")
        other = make_item("other", product="S2B_MSIL2A_20260105T153629_N0512_R068_T17NRG_20260106T000000.SAFE")
        item, label = stac.matching_item([other, exact], make_scene())
        self.assertEqual((item.id, label), ("exact", "same_product"))

    def test_same_acquisition_other_processing(self):
        other = make_item("other", product="S2B_MSIL2A_20260105T153629_N0512_R068_T17NRG_20260106T000000.SAFE",
                          stamp="2026-01-05T15:41:36Z")
        item, label = stac.matching_item([other], make_scene())
        self.assertEqual((item.id, label), ("other", "same_acquisition_different_processing"))

    def test_newest_processing_is_chosen(self):
        old = make_item("old", product="S2B_x_T17NRG_old.SAFE", **{"s2:generation_time": "2026-01-06T00:00:00Z"})
        new = make_item("new", product="S2B_x_T17NRG_new.SAFE", **{"s2:generation_time": "2026-01-07T00:00:00Z"})
        item, _ = stac.matching_item([old, new], make_scene())
        self.assertEqual(item.id, "new")

    def test_other_satellite_tile_or_time_is_rejected(self):
        wrong_platform = make_item("a", product="S2A_x_T17NRG_a.SAFE", platform="sentinel-2a")
        wrong_tile = make_item("b", product="S2B_x_T18NRG_b.SAFE", **{"s2:mgrs_tile": "18NRG"})
        wrong_time = make_item("c", product="S2B_x_T17NRG_c.SAFE", stamp="2026-01-05T15:42:35Z")
        with self.assertRaises(LookupError):
            stac.matching_item([wrong_platform, wrong_tile, wrong_time], make_scene())

    def test_same_catalog_needs_no_search(self):
        scene = make_scene()
        scene.item = make_item()
        self.assertEqual(stac.find_item(scene, "earth-search"), (scene.item, "same_product"))

    def test_search_interval_excludes_the_end_date(self):
        text = stac.search_interval("2026-01-01", "2026-02-01")
        self.assertEqual(text, "2026-01-01T00:00:00+00:00/2026-01-31T23:59:59.999999+00:00")


class CalibrationTests(unittest.TestCase):
    def test_earth_search_with_offset_applied(self):
        item = make_item(**{"earthsearch:boa_offset_applied": True})
        for key in stac.STAC_BANDS.values():
            item.assets[key].extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        assets, calibration, metadata_bytes = stac.calibrated_assets(item, "earth-search")
        self.assertEqual(set(calibration), set(stac.SPECTRAL_BANDS))
        self.assertTrue(all(entry["offset"] == 0.0 for entry in calibration.values()))
        self.assertEqual(metadata_bytes, 0)
        self.assertEqual(sorted(assets), sorted(stac.COMMON_BANDS))

    def test_explicit_calibration_is_kept(self):
        assets, calibration, _ = stac.calibrated_assets(make_item(), "earth-search")
        self.assertEqual(calibration["B02"], {"scale": 0.0001, "offset": -0.1})

    def test_missing_band(self):
        item = make_item()
        del item.assets["swir16"]
        with self.assertRaises(ValueError):
            stac.calibrated_assets(item, "earth-search")

    def test_missing_calibration_without_metadata(self):
        item = make_item()
        item.assets["red"].extra_fields = {}
        with self.assertRaises(ValueError):
            stac.calibrated_assets(item, "earth-search")

    def test_boa_xml_fallback(self):
        item = make_item()
        item.assets["red"].extra_fields = {}
        item.assets["product-metadata"] = SimpleNamespace(href="https://example.com/meta.xml", extra_fields={})
        offsets = "".join(f'<BOA_ADD_OFFSET band_id="{n}">-1000</BOA_ADD_OFFSET>' for n in range(13))
        xml = ("<root><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
               f"<PROCESSING_BASELINE>05.11</PROCESSING_BASELINE>{offsets}</root>")
        response = MagicMock(content=xml.encode())
        response.__enter__.return_value = response
        with patch("requests.get", return_value=response):
            _, calibration, metadata_bytes = stac.calibrated_assets(item, "earth-search")
        self.assertAlmostEqual(calibration["B04"]["scale"], 0.0001)
        self.assertAlmostEqual(calibration["B04"]["offset"], -0.1)
        self.assertEqual(metadata_bytes, len(xml))

    def test_planetary_computer_urls_are_signed(self):
        item = make_item()
        for band in stac.COMMON_BANDS:
            item.assets[band] = item.assets.pop(stac.STAC_BANDS[band], None) or SimpleNamespace(
                href="", extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
        with patch("s2gcs.stac.sign_pc_url", side_effect=lambda url, tokens: url + "?sig=1"):
            assets, _, _ = stac.calibrated_assets(item, "planetary-computer")
        self.assertTrue(all(asset.href.endswith("?sig=1") for asset in assets.values()))


if __name__ == "__main__":
    unittest.main()
