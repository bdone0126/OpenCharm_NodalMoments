# Numerical inputs

The 33 CSV and NPZ files in this directory are the fixed inputs and numerical witnesses for the paper. The [main README](../README.md) maps each file to its verification script and gives the experimental sources.

- Sections 2–4 and appendices A–B use the reduced traces, isolated roots and contact matrices.
- Sections 5–7 and appendices D–E use the two response grids, fit parameters, moment witnesses and checks of the numerical bounds.

Run `python3 verify.py` from the repository root. The verifier checks the original file bytes against `SHA256SUMS` before calculation. Keep the CSV files at their stored precision.
