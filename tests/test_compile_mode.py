"""The FuryFast choice reaches FuryNo5 through the plan file."""
import unittest
from furyfast_core import server as F


class CompileModeTest(unittest.TestCase):
    def test_choice_travels_in_the_plan_file(self):
        F.S["split"] = F.S["compile"] = None
        self.assertIsNone(F.split_plan_file())
        self.assertEqual(F.compile_view()["mode"], "whole")
        F.set_compile(dict(preview=dict(split_saving=dict(edfs=8, boundary_bytes=100))))
        self.assertIsNone(F.split_plan_file())   # a preview alone is not a choice
        F.set_compile(dict(mode="split_saving"))
        self.assertEqual((F.split_plan_file()["compile_mode"], F.split_plan_file()["rules"]), ("split_saving", []))
        self.assertEqual(F.compile_view()["preview"]["split_saving"]["edfs"], 8)
        F.set_compile(dict(part_layers=True))
        self.assertTrue(F.split_plan_file()["part_layers"])
        for bad in (dict(part_layers="yes"), dict(mode="fast"), dict(), dict(preview=dict(whole=dict(edfs=-1, boundary_bytes=0)))):
            with self.assertRaises(ValueError):
                F.set_compile(bad)


if __name__ == '__main__':
    unittest.main()
