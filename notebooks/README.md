# Notebooks

Conventions for exploratory notebooks in LandLens:

- **Naming:** `NN-short-topic.ipynb` (for example, `01-eda-class-balance.ipynb`).
- **Outputs:** Cell outputs and execution metadata are stripped automatically by `nbstripout` via pre-commit so diffs stay clean.
- **Where code goes:** Reusable data, modeling, and evaluation code belongs in `src/landlens/`; notebooks import from the installed `landlens` package rather than duplicating logic.
- **Seeding:** Call `landlens.seed.set_seed(...)` near the top of every notebook that samples or shuffles data.
- **Kaggle:** [kaggle/](kaggle/README.md) holds the notebooks that trained and tested the models. They are kept as they ran, so the rules above do not apply to them.
