# OSCC cancer stem cell fraction reconciliation: code and data

Code and data for a re-analysis of cancer stem cell (CSC) fractions in oral squamous cell
carcinoma. The analysis compares CSC fractions computed from a published Markov model of
ALDH/CD24 marker states (Vipparthi et al., 2022) with fractions measured in the same and related
studies. An accompanying manuscript is in preparation; it is not part of this repository.

## Contents

| folder | contents |
|---|---|
| `06_code/` | The Markov model (`oscc_model.py`), its parameter set, its test suite (`test_oscc_model.py`), the value-extraction script (`extract_values.py`) and a Markdown-to-PDF helper (`md2pdf.py`) |
| `07_data/` | Extracted values with per-value provenance, digitised repopulation measurements, ε (de-differentiation flux) bounds, calibration records, inter-rater and adjudication tables, and literature-screening records |

Folder numbers follow the authors' project folder.

## Reproducing the model checks

```bash
cd 06_code
python3 test_oscc_model.py      # expects 56/56 passed
```

Needs Python 3 with NumPy. `md2pdf.py` additionally needs ReportLab and Matplotlib.

## Notes on the data

- `07_data/csc_extracted_values.csv` and `S1_provenance_table.csv` are the core tables; every
  value carries its source figure or table.
- `reviewer_3_KEY_do_not_send.csv` is the answer key that was withheld during a blinded
  adjudication round. That round is finished, and the file is kept as part of the record.
- Raw Scopus exports are not included, because they are Elsevier records with abstracts. The
  screening decisions made from them are included (`scopus_*.csv`, `b3_*`, `b5_*`).
- Source articles are not redistributed. They are listed with DOIs in `07_data/reference_list.csv`.

## Archival copy

The archival version of the data and code is the Mendeley Data deposit:

Wong, G.R., Choon, Y.F., Choon, Y.W., 2026. Extracted values, digitisation records and Markov model for a re-analysis of
cancer stem cell fractions in oral squamous cell carcinoma. Mendeley Data, v1.
https://doi.org/10.17632/bfckyn6b4f.1

## Related

- Code only, as a standalone repository: https://github.com/choonyeefan/oscc-csc-markov-model

## Licence

- **Code** (`06_code/`): MIT licence, see [`LICENSE`](LICENSE).
- **Data** (`07_data/`): CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).

Please cite the dataset above and, once published, the article.
