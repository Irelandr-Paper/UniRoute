import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/preprocess/convert_vecity_prt_sf.py"
CITIES = {"bj": "Beijing", "cd": "Chengdu", "xa": "Xian", "prt": "Porto", "sf": "SanFrancisco"}
CORE_FILES = {"road_info.csv", "adj_info.csv", "road_neighbor.json", "poi_info.csv",
              "road2poi.json", "traj_11.csv"}


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


class VecCityConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        self.trip_counts = {}
        for count, prefix in enumerate(CITIES, 1):
            self.trip_counts[prefix] = count
            city = self.raw / prefix
            city.mkdir(parents=True)
            write_table(city / f"{prefix}.geo", ["traffic_type", "geo_uid", "road_id", "poi_id", "geo_location"], [
                ["road", 10, 0, "", "[[0,0],[0.01,0.01]]"],
                ["road", 11, 1, "", "[[0.01,0.01],[0.02,0.02]]"],
                ["poi", 12, "", 0, "[0,0]"],
            ])
            write_table(city / f"{prefix}.grel", ["rel_type", "orig_geo_id", "dest_geo_id"],
                        [["road2road", 10, 11], ["road2poi", 11, 12]])
            write_table(city / f"{prefix}.cdtraj", ["geo_id", "time", "user_id", "traj_uid"],
                        ([road, f"2020-01-01 00:0{minute}:00", 1, trip] for trip in range(count)
                         for minute, road in enumerate([10, 11])))

    def convert(self, output, *options):
        process = subprocess.run([sys.executable, str(SCRIPT), "--vecity-root", str(self.raw),
                                  "--output-root", str(output), *options], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads((output / "conversion_summary.json").read_text(encoding="utf-8"))["cities"]

    def test_all_cities(self):
        output = self.root / "all"
        reports = self.convert(output, "--all-cities")
        self.assertEqual({path.name for path in output.iterdir() if path.is_dir()}, set(CITIES.values()))
        self.assertCountEqual([(r["prefix"], r["city_name"]) for r in reports], CITIES.items())
        for report in reports:
            prefix = report["prefix"]
            with self.subTest(prefix=prefix):
                city = output / CITIES[prefix]
                self.assertEqual(report["entity_counts"], {"road": 2, "poi": 1,
                                 "trajs": self.trip_counts[prefix], "traj_points": 2 * self.trip_counts[prefix]})
                self.assertEqual(set(report["core_outputs"]), CORE_FILES)
                self.assertTrue(all((city / name).is_file() for name in CORE_FILES))
                self.assertEqual(json.loads((city / "conversion_report.json").read_text(encoding="utf-8")), report)
                with (city / "traj_11.csv").open(encoding="utf-8", newline="") as stream:
                    paths = [json.loads(row["path"]) for row in csv.DictReader(stream, delimiter=";")]
                self.assertEqual(paths, [[0, 1]] * self.trip_counts[prefix])

    def test_single_city_selection(self):
        for options, expected in [((), "Xian"), (("--prefix", "prt"), "Porto")]:
            with self.subTest(options=options):
                output = self.root / expected
                reports = self.convert(output, *options)
                self.assertEqual([report["city_name"] for report in reports], [expected])
                self.assertEqual([path.name for path in output.iterdir() if path.is_dir()], [expected])


if __name__ == "__main__":
    unittest.main()
