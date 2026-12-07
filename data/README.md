# Data

## Source

- **Dataset:** Adult (also known as "Census Income")
- **Repository:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/dataset/2/adult
- **DOI:** https://doi.org/10.24432/C5XW20
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Citation

Becker, B. and Kohavi, R. (1996) *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

Dataset paper: Kohavi, R. (1996) 'Scaling up the accuracy of Naive-Bayes classifiers: a decision-tree hybrid', *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)*, pp. 202–207.

## Files in `data/raw/`

The files are exactly as downloaded and are never modified by the code.

| File | Contents | Rows | SHA-256 |
|---|---|---|---|
| `adult.data` | Records, originally the training set | 32,561 | `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d` |
| `adult.test` | Records, originally the test set (first line is a note, not data) | 16,281 | `a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05` |
| `adult.names` | Text description of the dataset and its variables (not loaded by the code) | — | `c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a` |

Each record has 14 features and the target `income` (`<=50K` or `>50K`). There is no ID column.

## How to obtain the same data

1. Go to https://archive.ics.uci.edu/dataset/2/adult and click **Download** (this gives `adult.zip`).
2. Unzip it.
3. Copy `adult.data`, `adult.test` and `adult.names` into `data/raw/`. The other files in the zip (`Index`, `old.adult.names`) are not used.
4. Optional check: `shasum -a 256 data/raw/adult.*` should print the hashes in the table above.

## Format notes

- No header row; column names are listed in `adult.names`.
- Values are separated by a comma followed by a space.
- Missing values are written as `?` (in `workclass`, `occupation` and `native-country`).
- In `adult.test`, target labels end with a full stop (`>50K.`, `<=50K.`).
