"""Compare live decisions and timing with the frozen budget study."""
import csv
import gzip
import unittest
import server


class Integration(unittest.TestCase):
    def test_matched_races(self):
        source = server.FROZEN.parent / "budget_test.csv.gz"
        checked = set()
        with gzip.open(source, "rt") as stream:
            for record in csv.DictReader(stream):
                kind = record["agent"]
                if (int(record["case"]) % 1000000 != 820002
                        or record["seed"] not in ("0", "2101")
                        or record["budget"] != {"fixed": "0", "dueling": "24000",
                                               "standard": "48000"}.get(kind)):
                    continue
                family = record["family"]
                params = dict(family=family, replicate=820002, seed=2101, kind=kind)
                laps = [server.step(dict(params, lap=n)) for n in range(1, 63)]
                self.assertEqual("".join(str(r["action"]) for r in laps), record["actions"])
                self.assertAlmostEqual(laps[-1]["elapsed"], float(record["seconds"]))
                self.assertEqual(laps[27], server.step(dict(params, lap=28)))
                self.assertTrue(laps[-1]["done"])
                checked.add((family, kind))
        self.assertEqual(len(checked), 9)


if __name__ == "__main__":
    unittest.main()
