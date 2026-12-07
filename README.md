# DS4400 AE2: Predicting whether income exceeds $50K (UCI Adult)

## Project structure

```
config.json        settings (random seed, data and output paths)
requirements.txt   exact package versions
data/
  README.md        data source, citation, license and download steps
  raw/             unchanged UCI Adult files
notebooks/
  ae2_analysis.ipynb   the full analysis, run top to bottom
src/               helper Python modules
outputs/
  figures/         saved figures
  tables/          saved tables
  metrics/         saved scores
tests/             tests
```

## Setup

Requires Python 3.12. From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run the whole notebook from top to bottom:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ae2_analysis.ipynb
```

Or open it with `jupyter notebook notebooks/ae2_analysis.ipynb` and use *Kernel → Restart & Run All*.

**Run time:** to be measured when the analysis is complete.

## Where each report figure and table is produced

To be completed as the analysis is built.

| Report item | Notebook section | Output file |
|---|---|---|
| | | |
