# OPEN_QUESTIONS (Appendix R4) — wsw-body-to-ned

| # | question (for the team / organisers) | default assumed meanwhile |
|---|---|---|
| Q1 | Will the organisers supply BNO055 flight logs for E7, and in which column format? | none supplied: real results NOT MEASURED; `config/column_map.example.yaml` has empty, documented profiles for a future file |
| Q2 | How is the BNO055 board mounted on the payload (which chip axis points forward)? | chip x forward, y left, z up (FLU, as in satsim); change `config/site.yaml` mapping if not |
| Q3 | Can the team log flight-plan segment labels (hover / forward / yaw) with the data? | recommended (`segment` column): the |a|-based rule cannot reject constant acceleration (docs/TWIN_SENSITIVITY_E7.md) |
| Q4 | The BNO055 datasheet (BST-BNO055-DS000) is not in the repo folder; may a copy be added to hackathon-documents? | register map and scale factors taken from satsim's model code, which cites the datasheet and is verified against the Adafruit driver |
| Q5 | Should g_NED be 9.81 (challenge text) or the local gravity at the test site? | 9.81 (`--g` changes it); the angle metrics do not depend on it, the norm residual carries a constant 0.0034 m/s^2 against the twin's 9.80665 |
