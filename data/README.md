# Data (not included)

The data files are **not part of this repository**. They contain clinical records of real patients
(patient IDs, birth dates, full medical reports) and cannot be shared publicly. Everything in this
folder except this README is ignored by git.

To run the code, place these files here:

| File | Produced by | Used by |
|---|---|---|
| `Database EcoTSA-Coronaropatia.xlsx` | original dataset | `summarization/1_summarize_reports.py`, notebooks `02`, `04`, `05` |
| `dataset_riassunto_250_parole.xlsx` | `summarization/1_summarize_reports.py` | intermediate output only |
| `dataset_riassunto_definitivo.xlsx` | `summarization/2_resummarize_long_reports.py` | notebooks `01`, `03` (final dataset for all summary-based results) |

## Columns used by the code

| Column | Content |
|---|---|
| `REFERTO` | Free-text coronary CT angiography report, in Italian |
| `REFERTO_RIASSUNTO` | LLM summary of `REFERTO` (only in the `dataset_riassunto_*` files) |
| `CORONAROPATIA` | Target label: 1 = coronary artery disease, 0 = none |

## Notes

- In `Database EcoTSA-Coronaropatia.xlsx` the column names are on the **second** row, so it's read
  with `pd.read_excel(..., header=1)`. The `dataset_riassunto_*` files have them on the first row.
- Rows with a missing report or label are dropped, which leaves 309 records for the summary-based
  experiments (about 230 negative and 79 positive).
- Step 2 of summarization reads `dataset_riassunto_corretto.xlsx`, which came from an intermediate
  step between steps 1 and 2. That step is not part of this repository.
