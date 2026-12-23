"""Synthetic unit tests and an end-to-end pipeline check. No study data are loaded."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import longitudinal
import predict
import prepare
import sources
import verify
from longitudinal import components, km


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
                    rows = prepare.align(released, "cog", "cogstate")
                self.assertEqual(bool(rows.valid.iloc[0]), accepted)

    def test_complete_baseline_and_screening_moca_rules(self):
        base = pd.DataFrame([dict(PATNO="example", EVENT_ID="BL", cm=100, EDUCYRS=12, moca=27)])
        items = dict.fromkeys(prepare.MOCA, 1)
        bl_form = pd.DataFrame([dict(PATNO="example", EVENT_ID="BL", fm=100, **items)])
        with patch.object(prepare, "form", return_value=bl_form):
            linked = prepare.align(base, "moca", "moca")
        self.assertTrue(bool(linked.valid.iloc[0]))
        self.assertFalse(bool(linked.screen.iloc[0]))
        self.assertEqual(linked.val.iloc[0], 27)

        sc_form = pd.DataFrame([dict(PATNO="example", EVENT_ID="SC", fm=95, **items)])
        with patch.object(prepare, "form", return_value=sc_form):
            linked_sc = prepare.align(base, "moca", "moca")
        self.assertTrue(bool(linked_sc.valid.iloc[0]))
        self.assertTrue(bool(linked_sc.screen.iloc[0]))
        self.assertEqual(linked_sc.val.iloc[0], 27)

    def test_prediction_origin_excludes_clinical_month_before_enrolment_or_start(self):
        base = pd.DataFrame(
            [
                dict(PATNO="ok", EVENT_ID="BL", cm=24300),
                dict(PATNO="early_enroll", EVENT_ID="BL", cm=24300),
                dict(PATNO="early_start", EVENT_ID="BL", cm=24300),
            ]
        )
        status = pd.DataFrame(
            [
                dict(PATNO="ok", ENROLL_DATE="06/2025"),
                dict(PATNO="early_enroll", ENROLL_DATE="07/2025"),
                dict(PATNO="early_start", ENROLL_DATE="06/2025"),
            ]
        )
        start = pd.DataFrame(
            [
                dict(PATNO="ok", EVENT_ID="BL", INFODT="06/2025"),
                dict(PATNO="early_start", EVENT_ID="BL", INFODT="07/2025"),
            ]
        )
        # 2025*12 + 6 = 24306
        base["cm"] = 2025 * 12 + 6
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with (
                patch.object(prepare, "WORK", work),
                patch.object(
                    prepare,
                    "baseline_file",
                    side_effect=lambda name: start if name == "Baseline_Visit_Start" else status,
                ),
            ):
                clock = prepare.timing(base).set_index("PATNO")
        self.assertTrue(bool(clock.loc["ok", "eligible"]))
        self.assertFalse(bool(clock.loc["early_enroll", "eligible"]))
        self.assertFalse(bool(clock.loc["early_start", "eligible"]))

    def test_treatment_form_harmonized_and_component_conflict(self):
        frame = pd.DataFrame(
            [
                dict(PDTRTMNT=0, PDMEDYN=0, DBSYN=0),
                dict(PDTRTMNT=1, PDMEDYN=1, DBSYN=0),
                dict(PDTRTMNT=np.nan, PDMEDYN=0, DBSYN=1),
                dict(PDTRTMNT=0, PDMEDYN=1, DBSYN=0),
            ]
        )
        out = prepare.treatment_form(frame)
        self.assertEqual(out.iloc[0], 0.0)
        self.assertEqual(out.iloc[1], 1.0)
        self.assertEqual(out.iloc[2], 1.0)
        self.assertTrue(pd.isna(out.iloc[3]))

    def test_earlier_valid_target_wins_a_tie_and_drops_duplicate_months(self):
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
                    eligible=True,
                    part2_month=100 + gap,
                    updrs2_score=score,
                    part2_quality=score,
                )
            )
        labels, _ = prepare.pick(pd.DataFrame(rows), "motor")
        self.assertTrue(pd.isna(labels.old_y.iloc[0]))
        self.assertEqual(labels.new_y.iloc[0], 8)
        self.assertFalse(bool(labels.common.iloc[0]))

    def test_transformations_and_14_column_encoding_use_training_rows_only(self):
        x = np.ones((5, len(prepare.BASE)))
        x[:, 0] = [2, 4, 6, np.nan, 100]
        h_idx = prepare.BASE.index("handed")
        x[:, h_idx] = [1, 1, 2, np.nan, 3]
        train = np.array([True, True, True, False, False])

        direct = predict.transform(x, train, review=False)
        self.assertEqual(direct.shape[1], 13)
        np.testing.assert_allclose(direct[3, 0], 0.0)

        full = predict.transform(x, train, review=True)
        self.assertEqual(full.shape[1], 14)
        # Missing handedness in test row 3 is imputed to training mode (1 = right-handed),
        # so its left and mixed indicators match row 0 (right-handed).
        np.testing.assert_allclose(full[3, -2:], full[0, -2:])
        # Mixed-handed test row 4 has higher mixed indicator than right-handed row 0.
        self.assertGreater(full[4, -1], full[0, -1])

    def test_form_month_changes_the_event_horizon(self):
        events = np.array([1, 1, 0])
        scheduled = km(np.array([12, 24, 30]), events)
        recorded = km(np.array([12, 25, 30]), events)
        np.testing.assert_allclose(scheduled, [2 / 3, 2 / 3])
        np.testing.assert_allclose(recorded, [1 / 3, 2 / 3])

    def test_questionnaire_cutoff_and_special_code(self):
        visits = pd.DataFrame(
            [
                dict(
                    PATNO="demo",
                    EVENT_ID="BL",
                    plan=0,
                    cm=prepare.CUTOFF,
                    blm=prepare.CUTOFF,
                )
            ]
        )
        form = dict(
            PATNO="demo",
            EVENT_ID="BL",
            **{"SCAU" + str(i): 1 for i in range(1, 22)},
        )
        form["SCAU8"] = 9
        for offset in (0, 1):
            with patch.object(
                prepare,
                "form",
                return_value=pd.DataFrame([dict(form, fm=prepare.CUTOFF + offset)]),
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

    def test_end_to_end_synthetic_pipeline(self):
        """Exercise sources -> prepare -> predict -> longitudinal -> verify -> tables -> figures."""
        rng = np.random.default_rng(1234)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            work = base / "work"
            out = base / "out"
            panel_path = work / "panel.parquet"
            for sub in [
                "curated",
                "clinical_20260929",
                "questionnaires_20261022",
                "clinical_20261116/Raw Tables",
                "diagnosis_medication_20261214",
            ]:
                (raw / sub).mkdir(parents=True, exist_ok=True)

            curated_rows = []
            status_rows, start_rows = [], []
            cog_rows, moca_rows = [], []
            gds_rows, ess_rows, stai_rows = [], [], []
            vital_rows, p2_rows, p3_rows, scopa_rows = [], [], [], []
            dx_rows, feat_rows, oldmed_rows, ledd_rows = [], [], [], []

            # 40 synthetic PD participants + 10 synthetic prodromal participants
            for i in range(40):
                pid = f"P{i:03d}"
                age_bl = float(55 + (i % 20))
                agediag = age_bl - 1.5
                ageonset = age_bl - 3.0
                sex = i % 2
                educ = 12 + (i % 6)
                handed = [1, 1, 1, 2, 3][i % 5]
                ht = 170.0 if i != 0 else 5.0  # synthetic invalid height in one participant
                wt = 72.0
                bmi = wt / (ht / 100.0) ** 2
                bl_tx = 0 if i < 30 else 1
                bl_cog = 1 if i < 34 else 2
                bl_p2 = int(4 + (i % 10))
                v06_p2 = int(min(52, bl_p2 + 2 + (i % 5)))
                v06_cog = 2 if (i < 34 and i % 3 == 0) else 1

                # Participant 0 has clinical month before enrolment so BMI error exits prediction
                enroll_dt = "02/2023" if i == 0 else "01/2023"
                status_rows.append(dict(PATNO=pid, ENROLL_DATE=enroll_dt))
                start_rows.append(dict(PATNO=pid, EVENT_ID="BL", INFODT="01/2023"))
                dx_rows.append(
                    dict(
                        PATNO=pid, EVENT_ID="BL", INFODT="01/2023", PDDXDT="07/2021", SXDT="01/2020"
                    )
                )
                feat_rows.append(
                    dict(
                        PATNO=pid,
                        EVENT_ID="BL",
                        INFODT="01/2023",
                        PDDXDT="07/2021",
                        SXYEAR=2020,
                        SXMO=1,
                    )
                )
                oldmed_rows.append(
                    dict(
                        PATNO=pid,
                        EVENT_ID="BL",
                        F_STATUS="S",
                        INFODT="01/2023",
                        PDMEDYN=bl_tx,
                        ONLDOPA=bl_tx,
                        ONDOPAG=0,
                        ONOTHER=0,
                    )
                )
                if i == 1:
                    ledd_rows.append(
                        dict(PATNO=pid, STARTDT="01/2022", STOPDT="12/2025", LEDTRT="rasagiline")
                    )

                visits = [
                    ("BL", "01/2023", "01/2023", bl_tx, bl_p2, bl_cog),
                    ("V04", "01/2024", "01/2024", 1 if i < 10 else bl_tx, bl_p2 + 1, 1),
                    (
                        "V06",
                        "02/2025" if i % 4 == 0 else "01/2025",
                        "02/2025" if i % 4 == 0 else "01/2025",
                        1 if i < 18 else bl_tx,
                        v06_p2,
                        v06_cog,
                    ),
                    ("V08", "01/2026", "01/2026", 1 if i < 24 else bl_tx, v06_p2 + 1, v06_cog),
                ]
                for ev, vdate, fdate_tx, tx_val, p2_val, cog_val in visits:
                    curated_rows.append(
                        dict(
                            PATNO=pid,
                            EVENT_ID=ev,
                            COHORT=1,
                            visit_date=vdate,
                            age=age_bl,
                            age_at_visit=age_bl + (0 if ev == "BL" else 1 if ev == "V04" else 2),
                            SEX=sex,
                            EDUCYRS=educ,
                            handed=handed,
                            agediag=agediag,
                            ageonset=ageonset,
                            duration_yrs=1.5,
                            BMI=bmi,
                            gds=3.0,
                            ess=5.0,
                            stai_state=32.0,
                            PDTRTMNT=tx_val,
                            LEDD=100.0 if (tx_val == 1 or i == 1) else 0.0,
                            moca=27.0 if educ <= 12 else 26.0,
                            updrs2_score=float(p2_val),
                            cogstate=float(cog_val),
                            scopa=np.nan,
                        )
                    )
                    p2_items = {c: 0 for c in prepare.PART2}
                    rem = p2_val
                    for c in prepare.PART2:
                        take = min(4, rem)
                        p2_items[c] = take
                        rem -= take
                    p2_rows.append(dict(PATNO=pid, EVENT_ID=ev, INFODT=vdate, **p2_items))
                    p3_rows.append(
                        dict(
                            PATNO=pid,
                            EVENT_ID=ev,
                            INFODT=fdate_tx,
                            PDTRTMNT=tx_val,
                            PDMEDYN=tx_val,
                            DBSYN=0,
                        )
                    )
                    cog_rows.append(
                        dict(
                            PATNO=pid,
                            EVENT_ID=ev,
                            INFODT=vdate,
                            PAG_NAME="COGCATG",
                            COGSTATE=cog_val,
                        )
                    )
                    if ev == "BL":
                        vital_rows.append(
                            dict(PATNO=pid, EVENT_ID="BL", INFODT=vdate, HTCM=ht, WGTKG=wt)
                        )
                        gds_items = {c: 0 for c in prepare.GDS}
                        for c in ["GDSSATIS", "GDSGSPIR", "GDSHAPPY", "GDSALIVE", "GDSENRGY"]:
                            gds_items[c] = 1
                        for c in ["GDSDROPD", "GDSEMPTY", "GDSBORED"]:
                            gds_items[c] = 1
                        gds_rows.append(dict(PATNO=pid, EVENT_ID="BL", INFODT=vdate, **gds_items))
                        ess_items = {f"ESS{k}": (1 if k <= 5 else 0) for k in range(1, 9)}
                        ess_rows.append(dict(PATNO=pid, EVENT_ID="BL", INFODT=vdate, **ess_items))
                        stai_items = {f"STAIAD{k}": 1 for k in range(1, 21)}
                        for k in [1, 2, 5, 8, 10, 11, 15, 16, 19, 20]:
                            stai_items[f"STAIAD{k}"] = 4
                        stai_items["STAIAD3"] = 4
                        stai_items["STAIAD4"] = 4
                        stai_items["STAIAD6"] = 4
                        stai_items["STAIAD7"] = 4
                        stai_rows.append(dict(PATNO=pid, EVENT_ID="BL", INFODT=vdate, **stai_items))
                        moca_items = dict.fromkeys(prepare.MOCA, 1)
                        moca_rows.append(dict(PATNO=pid, EVENT_ID="BL", INFODT=vdate, **moca_items))

            for i in range(10):
                pid = f"R{i:03d}"
                for ev, vdate, fdate, bump in [
                    ("BL", "01/2023", "01/2023", 0),
                    ("V04", "01/2024", "02/2024", 1),
                    ("V06", "01/2025", "02/2025", 2),
                ]:
                    curated_rows.append(
                        dict(
                            PATNO=pid,
                            EVENT_ID=ev,
                            COHORT=4,
                            visit_date=vdate,
                            age=60.0,
                            age_at_visit=60.0 + bump,
                            SEX=i % 2,
                            EDUCYRS=14.0,
                            handed=1.0,
                            agediag=np.nan,
                            ageonset=np.nan,
                            duration_yrs=np.nan,
                            BMI=24.0,
                            gds=1.0,
                            ess=2.0,
                            stai_state=25.0,
                            PDTRTMNT=0.0,
                            LEDD=0.0,
                            moca=28.0,
                            updrs2_score=1.0,
                            cogstate=1.0,
                            scopa=float(10 + bump),
                        )
                    )
                    s_items = {f"SCAU{k}": (1 if k <= 10 + bump else 0) for k in range(1, 22)}
                    if i == 0 and ev == "V04":
                        s_items["SCAU8"] = 9
                    scopa_rows.append(dict(PATNO=pid, EVENT_ID=ev, INFODT=fdate, **s_items))

            with pd.ExcelWriter(raw / "curated/PPMI_Curated_Data_Cut_Public_20260810.xlsx") as xl:
                pd.DataFrame(curated_rows).to_excel(xl, sheet_name="20260810", index=False)
            pd.DataFrame(status_rows).to_csv(
                raw / "clinical_20260929/Participant_Status_29Sep2026.csv", index=False
            )
            pd.DataFrame(start_rows).to_csv(
                raw / "clinical_20260929/Baseline_Visit_Start_29Sep2026.csv", index=False
            )
            pd.DataFrame(cog_rows).to_csv(
                raw / "clinical_20260929/Cognitive_Categorization_29Sep2026.csv", index=False
            )
            pd.DataFrame(moca_rows).to_csv(
                raw / "clinical_20260929/Montreal_Cognitive_Assessment__MoCA__29Sep2026.csv",
                index=False,
            )
            pd.DataFrame(gds_rows).to_csv(
                raw
                / "questionnaires_20261022/Geriatric_Depression_Scale__Short_Version__21Oct2026.csv",
                index=False,
            )
            pd.DataFrame(ess_rows).to_csv(
                raw / "questionnaires_20261022/Epworth_Sleepiness_Scale_21Oct2026.csv", index=False
            )
            pd.DataFrame(stai_rows).to_csv(
                raw
                / "questionnaires_20261022/State-Trait_Anxiety_Inventory_for_Adults_21Oct2026.csv",
                index=False,
            )
            pd.DataFrame(vital_rows).to_csv(
                raw / "clinical_20261116/Raw Tables/Vital_Signs_16Nov2026.csv", index=False
            )
            pd.DataFrame(p2_rows).to_csv(
                raw
                / "clinical_20261116/Raw Tables/MDS_UPDRS_Part_II__Patient_Questionnaire_16Nov2026.csv",
                index=False,
            )
            pd.DataFrame(p3_rows).to_csv(
                raw / "clinical_20261116/Raw Tables/MDS-UPDRS_Part_III_16Nov2026.csv", index=False
            )
            pd.DataFrame(scopa_rows).to_csv(
                raw / "clinical_20261116/Raw Tables/SCOPA-AUT_16Nov2026.csv", index=False
            )
            pd.DataFrame(dx_rows).to_csv(
                raw / "diagnosis_medication_20261214/PD_Diagnosis_History_14Dec2026.csv",
                index=False,
            )
            pd.DataFrame(feat_rows).to_csv(
                raw / "diagnosis_medication_20261214/PD_Features-Archived_14Dec2026.csv",
                index=False,
            )
            pd.DataFrame(oldmed_rows).to_csv(
                raw / "diagnosis_medication_20261214/Use_of_PD_Medication-Archived_14Dec2026.csv",
                index=False,
            )
            pd.DataFrame(ledd_rows).to_csv(
                raw / "diagnosis_medication_20261214/LEDD_Concomitant_Medication_Log_14Dec2026.csv",
                index=False,
            )

            # Use 50 bootstrap resamples in the synthetic integration check to stay fast.
            def fast_interval(kind, deltas):
                r = np.random.default_rng(42410 if kind == "motor" else 42411)
                n = len(deltas)
                draws = deltas[r.integers(n, size=(50, n))].mean(axis=1)
                return np.quantile(draws, [0.025, 0.975]).tolist()

            with (
                patch.object(sources, "RAW", raw),
                patch.object(sources, "WORK", work),
                patch.object(sources, "OUT", out),
                patch.object(sources, "PANEL", panel_path),
                patch.object(prepare, "RAW", raw),
                patch.object(prepare, "WORK", work),
                patch.object(predict, "WORK", work),
                patch.object(predict, "paired_interval", side_effect=fast_interval),
                patch.object(longitudinal, "WORK", work),
                patch.object(verify, "WORK", work),
                patch.object(verify, "OUT", out),
            ):
                sources.extract()
                prepare.main()
                predict.main()
                res = {"tx": longitudinal.tx(), "auto": longitudinal.auto()}
                sources.save("longitudinal.json", res)
                import lifelines

                vdata = {
                    "source_checks": verify.verify_inputs(),
                    "prediction": verify.verify_prediction(),
                    "longitudinal": verify.verify_followup(),
                    "lifelines": lifelines.__version__,
                    "status": "passed",
                }
                sources.save("verification.json", vdata)
                for mod in ("tables", "figures"):
                    sys.modules.pop(mod, None)
                tables = importlib.import_module("tables")
                figures = importlib.import_module("figures")
                tables.native()
                tables.bridge()
                tables.others()
                figures.source()
                figures.shifts()
                figures.cumulative()

            self.assertEqual(len(list((out / "tables").glob("*.tex"))), 7)
            self.assertEqual(len(list((out / "figures").glob("*.pdf"))), 3)


if __name__ == "__main__":
    unittest.main()
