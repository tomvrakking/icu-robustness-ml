# Data

## Sources

| dataset | access | where it goes | use |
|---|---|---|---|
| [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) | credentialed (CITI course + data use agreement) | `data/raw/mimiciv/3.1/` | the results |
| [MIMIC-IV demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | open, Open Database License | `data/raw/mimiciv-demo/2.2/` (`python -m src.data.get_demo`) | trying the code, CI |

The demo has 100 patients, and 106 ICU stays are kept in the cohort. It passes `check_raw` with no problems. Only 5 of these stays have a death within 24 h, so `mortality_24h` is skipped: a task needs at least `training.min_event_patients` (5) training patients with an event, and some events in validation.

The repository itself has no data. Nothing under `data/` is committed, `.gitignore` also blocks `*.csv`, `*.gz` and `*.parquet` anywhere, and the tests run on invented data (`tests/fake_mimic.py`).

## Rules for patient-level data

These rules come from the PhysioNet data use agreement and the team's rules:
- Never commit, upload or paste rows, single predictions or screenshots of single stays anywhere outside the team. That includes GitHub, Notion, chats and AI tools.
- Aggregate results are fine: metrics, curves, counts.
- `run_all` prints aggregates only. Its error messages hide values unless `--show-errors` is given.
- Stay timelines (`src.visualization.patient_timeline`) show one patient: keep them within the team.

The demo is open, but treat it the same way, so the habits carry over to the real data.

## Citations

Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S., Celi, L. A., & Mark, R. (2024). MIMIC-IV (version 3.1). PhysioNet. https://doi.org/10.13026/kpb9-mt58

Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). MIMIC-IV Clinical Database Demo (version 2.2). PhysioNet. https://doi.org/10.13026/dp1f-ex47

Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation, 101(23), e215–e220.
