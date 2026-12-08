"""Tests for enrollment-time 转画 duplicate detection.

The supplementary entry must recognize the same drawing after rotation, uniform
scaling, translation, an outline start-point change or extra samples on an
existing edge, must point at the already-existing reference, and must never
grow the reference set.  Outlines that look alike but carry genuinely
different lateral veins must still be enrolled as separate references.
"""

import json
import math
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

from leafprofile.catalog import Store
from leafprofile.duplicates import find_duplicate
from leafprofile.desk import Desk
from leafprofile.matcher import Reference
from leafprofile.samples import references, specimen, trials
from leafprofile.web import handler_for


def transform_sketch(sketch, angle_deg=0.0, scale=1.0, tx=0.0, ty=0.0,
                     shift=0, densify=False, round_to=6):
    """Copy a sketch through a similarity transform plus ring edits.

    ``shift`` cyclically moves the serialized outline start and remaps the
    zero-based base/tip indices to the same physical landmarks; ``densify``
    inserts collinear samples on selected edges in edge order.  Vein strokes
    are transformed together with the outline.
    """
    angle = math.radians(angle_deg)
    cosine, sine = math.cos(angle), math.sin(angle)

    def transform(point):
        x, y = point
        value = [tx + scale * (cosine * x - sine * y),
                 ty + scale * (sine * x + cosine * y)]
        return [round(v, round_to) for v in value] if round_to else value

    source_outline = [transform(p) for p in sketch["outline"]]
    outline, positions = [], {}
    count = len(source_outline)
    for i, point in enumerate(source_outline):
        positions[i] = len(outline)
        outline.append(point)
        following = source_outline[(i + 1) % count]
        fractions = []
        if densify and i % 3 == 0:
            fractions.append(0.5)
        if densify and i % 7 == 0:
            fractions.append(0.28)
        for fraction in sorted(fractions):
            outline.append([
                point[0] * (1 - fraction) + following[0] * fraction,
                point[1] * (1 - fraction) + following[1] * fraction,
            ])
    base, tip = sketch["base"], sketch["tip"]
    if shift:
        moved = shift % len(outline)
        outline = outline[moved:] + outline[:moved]
        base = (positions[base] - moved) % len(outline)
        tip = (positions[tip] - moved) % len(outline)
    else:
        base, tip = positions[base], positions[tip]
    veins = [
        {"kind": stroke["kind"], "points": [transform(p) for p in stroke["points"]]}
        for stroke in sketch.get("veins", [])
    ]
    return {"outline": outline, "base": base, "tip": tip, "veins": veins}


def integer_rotate_copy(sketch):
    """The exact transform style used by the geometry descriptor tests."""
    def transform(points):
        return [[381 - 2 * y, 115 + 2 * x] for x, y in points]

    return {
        **sketch,
        "outline": transform(sketch["outline"]),
        "veins": [{**stroke, "points": transform(stroke["points"])}
                  for stroke in sketch["veins"]],
    }


def seeded_refs():
    return [Reference(**ref) for ref in references()]


class DuplicateDetectorTests(unittest.TestCase):
    def setUp(self):
        self.original = specimen(0.29, 0.24, -0.06, 10, 0.19)
        self.reference = Reference("saw-copy-source", "saw", "转画源参照", self.original)

    def assertDuplicateOfSource(self, variant):
        match = find_duplicate(variant, [self.reference])
        self.assertIsNotNone(match, "variant was not recognized as the same drawing")
        self.assertEqual("saw-copy-source", match.reference.id)
        self.assertLess(match.outline.mean_distance, 1e-4)
        self.assertLess(match.outline.max_distance, 1e-4)
        self.assertLess(match.veins.mean_cost, 1e-4)

    def test_rotation_scale_translation_are_invariant(self):
        self.assertDuplicateOfSource(transform_sketch(self.original, 45, 1.3, 500, -300))
        self.assertDuplicateOfSource(transform_sketch(self.original, -120, 0.7, 10, 999))
        self.assertDuplicateOfSource(transform_sketch(self.original, 90, 2.0, -200, 400))
        self.assertDuplicateOfSource(integer_rotate_copy(self.original))

    def test_outline_start_change_alone_cannot_evade_check(self):
        self.assertDuplicateOfSource(transform_sketch(self.original, shift=17))
        self.assertDuplicateOfSource(transform_sketch(self.original, shift=40))
        self.assertDuplicateOfSource(transform_sketch(self.original, shift=1))

    def test_extra_samples_on_edges_cannot_evade_check(self):
        self.assertDuplicateOfSource(transform_sketch(self.original, densify=True))

    def test_combined_edits_all_together(self):
        variant = transform_sketch(self.original, 37, 1.01, 50, 50, shift=9, densify=True)
        self.assertDuplicateOfSource(variant)

    def test_reversed_ring_traversal_still_matches(self):
        # Same polygon with the ring serialized in the opposite traversal order;
        # base/tip indices are remapped to the same landmarks.
        outline = self.original["outline"]
        count = len(outline)
        reversed_outline = [outline[0]] + list(reversed(outline[1:]))

        def remap(index):
            return 0 if index == 0 else count - index

        variant = {
            **self.original,
            "outline": reversed_outline,
            "base": remap(self.original["base"]),
            "tip": remap(self.original["tip"]),
        }
        self.assertDuplicateOfSource(variant)

    def test_densified_rotated_shifted_copy_matches_actual_library_ref(self):
        for seed in seeded_refs():
            variant = transform_sketch(seed.sketch, 63, 1.7, 300, -120,
                                       shift=12, densify=True)
            match = find_duplicate(variant, seeded_refs())
            self.assertIsNotNone(match, f"{seed.id} copy not recognized")
            self.assertEqual(seed.id, match.reference.id)

    def test_seeded_references_are_never_duplicates_of_each_other(self):
        refs = seeded_refs()
        for candidate in refs:
            others = [ref for ref in refs if ref.id != candidate.id]
            self.assertIsNone(
                find_duplicate(candidate.sketch, others),
                f"{candidate.id} was collapsed onto another seeded reference",
            )

    def test_same_outline_different_branch_count_is_not_duplicate(self):
        three = specimen(0.30, 0.10, 0.05, 3, 0.3)
        nine = specimen(0.30, 0.10, 0.05, 9, 0.3)
        ref_three = Reference("three", "reed", "三侧脉", three)
        ref_nine = Reference("nine", "fan", "九侧脉", nine)
        self.assertIsNone(find_duplicate(nine, [ref_three]))
        self.assertIsNone(find_duplicate(three, [ref_nine]))
        # The identical sketch still matches its own reference exactly.
        self.assertEqual("nine", find_duplicate(nine, [ref_three, ref_nine]).reference.id)

    def test_same_outline_and_count_but_different_vein_shapes_is_not_duplicate(self):
        original = specimen(0.29, 0.24, -0.06, 10, 0.19)
        altered = {**original, "veins": []}
        for stroke in original["veins"]:
            if stroke["kind"] != "branch":
                altered["veins"].append(stroke)
                continue
            altered["veins"].append({
                "kind": "branch",
                "points": [[p[0] + 15 if i == 0 else p[0] + 6,
                            p[1] * (1.0 if i == 0 else 1.25)]
                           for i, p in enumerate(stroke["points"])],
            })
        ref = Reference("base", "saw", "原侧脉", original)
        self.assertIsNone(find_duplicate(altered, [ref]))

    def test_veinless_similar_outline_is_not_duplicate_of_veined_reference(self):
        heart = next(ref for ref in seeded_refs() if ref.id == "heart-1")
        veinless = next(item["sketch"] for item in trials() if item["id"] == "no-veins")
        self.assertIsNone(find_duplicate(veinless, [heart]))

    def test_duplicate_returns_nearest_matching_reference(self):
        original = self.original
        near = specimen(0.29, 0.24, -0.06, 10, 0.77)  # same veins, different tooth phase
        refs = [
            Reference("exact", "saw", "精确源", original),
            Reference("near", "saw", "近似但不同", near),
        ]
        variant = transform_sketch(original, 12, 1.1, 5, 5, shift=3, densify=True)
        match = find_duplicate(variant, refs)
        self.assertIsNotNone(match)
        self.assertEqual("exact", match.reference.id)


class DeskEnrollDuplicateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "desk.sqlite3"
        self.desk = Desk(Store(self.path))

    def test_duplicate_of_enrolled_reference_points_to_it_without_growth(self):
        original = specimen(0.30, 0.10, 0.05, 5, 0.3)
        first = self.desk.submit(original, "实物甲 · 首次补录")
        enrolled = self.desk.enroll(first["id"], "fan", "实物甲")
        self.assertTrue(enrolled["added"])
        ref_id = enrolled["reference"]["id"]
        self.assertEqual(9, len(self.desk.store.snapshot()))

        copy_sketch = transform_sketch(original, -80, 0.6, -50, 800,
                                       shift=30, densify=True)
        second = self.desk.submit(copy_sketch, "实物甲 · 转动加密后再提交")
        result = self.desk.enroll(second["id"], "saw", "讲解员误选的类")

        self.assertFalse(result["added"])
        self.assertTrue(result["duplicate"])
        self.assertEqual(ref_id, result["reference"]["id"])
        self.assertEqual(ref_id, result["duplicate_of"]["id"])
        self.assertEqual("fan", result["duplicate_of"]["taxon"])
        self.assertEqual(first["id"], result["duplicate_of"]["case_id"])
        self.assertIn("outline", result["duplicate_of"]["match"])
        # No new reference row, and a reopened process sees the same library.
        self.assertEqual(9, len(self.desk.store.snapshot()))
        reopened = Desk(Store(self.path))
        self.assertEqual(9, len(reopened.store.snapshot()))
        self.assertEqual(9, reopened.bootstrap()["reference_count"])

        verdict = reopened.rerun(second["id"])
        active = next(item for item in verdict["verdicts"]
                       if item["id"] == verdict["active_verdict"])
        self.assertEqual(9, len(active["reference_ids"]))
        self.assertIn(ref_id, active["reference_ids"])
        # The verdict created at submit time also used the unchanged set.
        initial = second["verdicts"][0]
        self.assertEqual(9, len(initial["reference_ids"]))

    def test_duplicate_of_builtin_reference_points_to_seed(self):
        seed = list(references())[0]
        self.assertEqual("reed-1", seed["id"])
        copy_sketch = transform_sketch(seed["sketch"], 63, 1.7, 300, -120,
                                       shift=12, densify=True)
        case = self.desk.submit(copy_sketch, "内置参照的转画")
        result = self.desk.enroll(case["id"], "reed", None)
        self.assertFalse(result["added"])
        self.assertTrue(result["duplicate"])
        self.assertEqual("reed-1", result["reference"]["id"])
        self.assertIsNone(result["duplicate_of"]["case_id"])
        self.assertEqual(8, len(self.desk.store.snapshot()))

    def test_outline_similar_veins_different_both_enroll(self):
        first_sketch = specimen(0.30, 0.10, 0.05, 3, 0.3)
        second_sketch = specimen(0.30, 0.10, 0.05, 9, 0.3)
        first_case = self.desk.submit(first_sketch, "外缘相似 · 侧脉三笔")
        first_result = self.desk.enroll(first_case["id"], "reed", "实物乙甲")
        self.assertTrue(first_result["added"])
        self.assertEqual(9, len(self.desk.store.snapshot()))

        second_case = self.desk.submit(second_sketch, "外缘相似 · 侧脉九笔")
        second_result = self.desk.enroll(second_case["id"], "fan", "实物乙乙")
        self.assertTrue(second_result["added"])
        self.assertFalse(second_result.get("duplicate", False))
        self.assertNotEqual(first_result["reference"]["id"],
                            second_result["reference"]["id"])
        self.assertEqual(10, len(self.desk.store.snapshot()))

        rerun = self.desk.rerun(second_case["id"])
        active = next(item for item in rerun["verdicts"]
                      if item["id"] == rerun["active_verdict"])
        self.assertEqual(10, len(active["reference_ids"]))
        self.assertIn(first_result["reference"]["id"], active["reference_ids"])
        self.assertIn(second_result["reference"]["id"], active["reference_ids"])

    def test_duplicate_then_distinct_decoy_in_same_library(self):
        original = specimen(0.22, 0.05, -0.1, 4, 0.5)
        case = self.desk.submit(original, "原件")
        enrolled = self.desk.enroll(case["id"], "reed", "原件参照")
        original_id = enrolled["reference"]["id"]

        duplicate_case = self.desk.submit(
            transform_sketch(original, 170, 1.25, 10, 10, shift=8, densify=True),
            "原件转画")
        duplicate_result = self.desk.enroll(duplicate_case["id"], "reed", None)
        self.assertEqual(original_id, duplicate_result["reference"]["id"])

        decoy = specimen(0.22, 0.05, -0.1, 7, 0.5)
        decoy_case = self.desk.submit(decoy, "同缘异脉")
        decoy_result = self.desk.enroll(decoy_case["id"], "reed", "同缘异脉参照")
        self.assertTrue(decoy_result["added"])
        self.assertEqual(10, len(self.desk.store.snapshot()))


class EnrollHttpDuplicateTests(unittest.TestCase):
    def test_enroll_endpoint_reports_duplicate_pointer_over_http(self):
        with tempfile.TemporaryDirectory() as temp:
            desk = Desk(Store(Path(temp) / "http.sqlite3"))
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(desk))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            origin = f"http://127.0.0.1:{server.server_port}"
            try:
                def request(path, data=None):
                    payload = None if data is None else json.dumps(data).encode()
                    headers = {} if data is None else {"Content-Type": "application/json"}
                    return urlopen(Request(origin + path, data=payload, headers=headers), timeout=5)

                original = specimen(0.31, 0.08, 0.02, 6, 0.4)
                with request("/api/cases", {"sketch": original, "title": "HTTP 原件"}) as response:
                    first = json.load(response)
                with request(f"/api/cases/{first['id']}/enroll",
                             {"taxon": "heart", "title": "HTTP 原件参照"}) as response:
                    enrolled = json.load(response)
                self.assertTrue(enrolled["added"])
                ref_id = enrolled["reference"]["id"]

                copy_sketch = transform_sketch(original, 55, 0.8, 20, -40,
                                               shift=21, densify=True)
                with request("/api/cases", {"sketch": copy_sketch, "title": "HTTP 转画"}) as response:
                    duplicate_case = json.load(response)
                with request(f"/api/cases/{duplicate_case['id']}/enroll",
                             {"taxon": "heart"}) as response:
                    self.assertEqual(200, response.status)
                    result = json.load(response)
                self.assertFalse(result["added"])
                self.assertTrue(result["duplicate"])
                self.assertEqual(ref_id, result["reference"]["id"])
                self.assertEqual(first["id"], result["duplicate_of"]["case_id"])

                with request("/api/bootstrap") as response:
                    bootstrap = json.load(response)
                self.assertEqual(9, bootstrap["reference_count"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
