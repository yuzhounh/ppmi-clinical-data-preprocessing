# Input files for the four analyses

Obtain authorised access from [PPMI](https://www.ppmi-info.org/access-data-specimens/download-data) (RRID:SCR_006431). Use the release and export dates listed below; later extracts can include amended values and different visit coverage.

Place the following paths under `data/raw/` or the directory identified by `PPMI_DATA_DIR`. Directory names group files by acquisition batch, and filenames record each export date.

```text
curated/
  PPMI_Curated_Data_Cut_Public_20260810.xlsx
clinical_20260929/
  Participant_Status_29Sep2026.csv
  Baseline_Visit_Start_29Sep2026.csv
  Cognitive_Categorization_29Sep2026.csv
  Montreal_Cognitive_Assessment__MoCA__29Sep2026.csv
questionnaires_20261022/
  Geriatric_Depression_Scale__Short_Version__21Oct2026.csv
  Epworth_Sleepiness_Scale_21Oct2026.csv
  State-Trait_Anxiety_Inventory_for_Adults_21Oct2026.csv
clinical_20261116/Raw Tables/
  Vital_Signs_16Nov2026.csv
  MDS_UPDRS_Part_II__Patient_Questionnaire_16Nov2026.csv
  MDS-UPDRS_Part_III_16Nov2026.csv
  SCOPA-AUT_16Nov2026.csv
diagnosis_medication_20261214/
  PD_Diagnosis_History_14Dec2026.csv
  LEDD_Concomitant_Medication_Log_14Dec2026.csv
  PD_Features-Archived_14Dec2026.csv
  Use_of_PD_Medication-Archived_14Dec2026.csv
```

The diagnosis and medication history loader also accepts the corresponding PPMI zip archives if placed under `diagnosis_medication_20261214/`.

The curated workbook uses sheet `20260810`. Its copy and the October questionnaires were retrieved on 22 October 2026; the December diagnosis and drug history tables were retrieved on 15 December 2026.
Keep the original column names and participant identifiers for linkage, and retain scheduled annual visits through July 2026.
For direct autonomic scoring the cutoff applies to the clinical visit month; the full workflow also requires the linked outcome, treatment and symptom forms to be dated by July 2026.

Do not commit input files, participant records, labels, validation partitions or individual predictions. The software license does not grant data access or redistribution rights.
