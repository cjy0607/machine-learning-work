# Data

This project uses the public **ULB Credit Card Fraud Detection** dataset, hosted on OpenML as `creditcard` (version 1).

- Source: <https://www.openml.org/d/1597>
- Direct ARFF download: <https://api.openml.org/data/v1/download/1673544/creditcard.arff>
- File size: 150,829,308 bytes
- MD5: `178bcf9bb1f31a3dfe12d0e577884add`
- Rows: 284,807; features: 31 (`Time`, `V1`-`V28`, `Amount`, `Class`)
- Positive class (`Class=1`): 492 transactions (0.173%)
- Duplicate rows: 1,081 (19 of them are fraud)

The raw file is **not** committed to Git because of its size. Run:

```bash
python src/download_data.py
python src/prepare_data.py
```

The ARFF file has 33 header lines; `src/data.py` reads the CSV part with `skiprows=33` and strips the quotes around the label.

Please cite the dataset together with the paper:

> A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015. DOI: 10.1109/SSCI.2015.33.

The original features have been anonymized with PCA (`V1`-`V28`); the original transaction context is not available.
