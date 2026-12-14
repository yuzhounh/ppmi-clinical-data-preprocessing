# Input files for the four analyses

Obtain authorised access from [PPMI](https://www.ppmi-info.org/access-data-specimens/download-data) (RRID:SCR_006431). Use the file versions listed below. Updated extracts can contain revised measurements and different visit coverage.

Place the following paths under `data/raw/` or the directory identified by `PPMI_DATA_DIR`. The directory names group the files by acquisition batch. The dates in the file names identify the release or export.

```text
curated/
  PPMI_Curated_Data_Cut_Public_20260810.xlsx
clinical_20260929/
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
```

The workbook uses sheet `20260810`. Its copy and the October questionnaires were retrieved on 22 October 2026.
Use the original column names and participant identifiers for linkage. Define the clinical panel using visits through July 2026.
For direct autonomic scoring the cutoff applies to the linked visit. The full workflow additionally requires the questionnaire itself to be dated by July 2026.

Do not commit input files, participant records, labels, validation partitions or individual predictions. The software license does not grant data access or redistribution rights.
