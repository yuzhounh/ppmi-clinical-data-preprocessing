"""Small examples with invented values. No study data are loaded."""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import prepare
import predict
from longitudinal import km, components


class ClinicalWorkflowTests(unittest.TestCase):
    def test_routine_cognitive_form_and_deadline(self):
        released = pd.DataFrame(
            [dict(PATNO="example", EVENT_ID="BL", cm=100, EDUCYRS=14, cogstate=1)]
        )
        form = dict(PATNO="example", EVENT_ID="BL", COGSTATE=1)
        for page, month, accepted in [
            ("COGCATG", 97, True),
            ("COGCATG", 100, True),
            ("COGCATG", 101, False),
            ("COGCATR", 100, False),
        ]:
            with self.subTest(page=page, month=month):
                source = pd.DataFrame([dict(form, PAG_NAME=page, fm=month)])
                with patch.object(prepare, "form", return_value=source):
                    rows, _ = prepare.align(released, "cog", "cogstate")
                self.assertEqual(rows.valid.iloc[0], accepted)

    def test_complete_baseline_needs_no_screening_form(self):
        row = dict(PATNO="example", EVENT_ID="BL")
        baseline = pd.DataFrame([dict(row, cm=100, EDUCYRS=15, moca=26)])
        source = pd.DataFrame([dict(row, fm=100, **dict.fromkeys(prepare.MOCA, 1))])
        with patch.object(prepare, "form", return_value=source):
            linked, _ = prepare.align(baseline, "moca", "moca")
        self.assertTrue(linked.valid.iloc[0])

    def test_earlier_valid_target_wins_a_tie(self):
        rows = []
        for visit, planned, gap, score in [
            ("BL", 0, 0, 2),
            ("V04", 12, 23, 8),
            ("V06", 24, 24, np.nan),
            ("V08", 36, 25, 10),
        ]:
            rows.append(
                dict(
                    PATNO="demo",
                    EVENT_ID=visit,
                    plan=planned,
                    gap=gap,
                    blm=100,
                    part2_month=100 + gap,
                    updrs2_score=score,
                    part2_quality=score,
                )
            )
        labels, _ = prepare.pick(pd.DataFrame(rows), "motor")
        self.assertTrue(pd.isna(labels.old_y.iloc[0]))
        self.assertEqual(labels.new_y.iloc[0], 8)
        self.assertFalse(labels.common.iloc[0])

    def test_scaling_and_imputation_use_training_rows(self):
        x = np.ones((4, len(prepare.BASE)))
        x[:, 0] = [2, 4, np.nan, 100]
        result = predict.transform(x, np.array([True, True, False, False]), False)
        np.testing.assert_allclose(result[:, 0], [-1, 1, 0, 97])

    def test_form_month_changes_the_event_horizon(self):
        events = np.array([1, 1, 0])
        scheduled = km(np.array([12, 24, 30]), events)
        recorded = km(np.array([12, 25, 30]), events)
        np.testing.assert_allclose(scheduled, [2 / 3, 2 / 3])
        np.testing.assert_allclose(recorded, [1 / 3, 2 / 3])

    def test_questionnaire_cutoff_and_special_code(self):
        visits = pd.DataFrame(
            [dict(PATNO="demo", EVENT_ID="BL", plan=0, cm=prepare.CUTOFF, blm=prepare.CUTOFF)]
        )
        form = dict(PATNO="demo", EVENT_ID="BL", **{"SCAU" + str(i): 1 for i in range(1, 22)})
        form["SCAU8"] = 9
        for offset in (0, 1):
            with patch.object(
                prepare, "form", return_value=pd.DataFrame([dict(form, fm=prepare.CUTOFF + offset)])
            ):
                result = prepare.autonomic(visits)
            self.assertEqual(result.simple.iloc[0], 20)
            self.assertEqual(result.strict.iloc[0], 23)
            if offset:
                self.assertTrue(pd.isna(result.reviewed.iloc[0]))
            else:
                self.assertEqual(result.reviewed.iloc[0], 23)

    def test_slope_is_within_person(self):
        t = pd.DataFrame(
            dict(
                PATNO=["a", "a", "b", "b"],
                plan=[0, 12, 0, 24],
                year=[0, 1, 0, 2],
                score=[1, 3, 15, 19],
            )
        )
        estimate, _ = components(t, "score", "year")
        self.assertAlmostEqual(estimate["slope"], 2.0)


if __name__ == "__main__":
    unittest.main()
