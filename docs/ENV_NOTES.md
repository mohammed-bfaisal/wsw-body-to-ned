# ENV_NOTES (Appendix R0), detected 2026-10-05

- OS: Windows 11 Pro 10.0.26200. Shells: PowerShell 5.1 (primary; no `&&`), Git Bash.
- Python: global `python` = 3.12.10 (`python`).
  Every dependency is already in the global interpreter; nothing was installed globally. For the R3 check of the
  installed entry point, `.venv-nasaplan` was created with `--system-site-packages` and this repo installed into it
  editable (`pip install --no-deps --no-build-isolation -e .`, no new packages); it is excluded through
  `.git/info/exclude`. Dependencies added by this run: none.
- Key libraries (global, nothing installed by this run): numpy 2.5.2, scipy 1.18.1, matplotlib 3.11.2,
  hypothesis 6.168.3, PyYAML 6.0.3, pytest 9.1.1, ruff 0.16.9, mypy 2.3.1.
- Tools: git 2.55.0; gcc / g++ 16.2.0 (MSYS2 ucrt64); ffmpeg 9.0.1; octave absent (not needed: MATLAB sources
  are read as specification only); pandoc absent (the report PDF is written with matplotlib's PdfPages);
  cmake absent.
- Network: reachable (5 s probe to pypi.org:443). Not used: everything works offline.
- Environment variables used: `PYTHONUTF8=1`; `PYTHONPATH=../wsw-satsim/src`
  (optional; tests/conftest.py also appends the sibling satsim `src` when it exists; set
  `BODYNED_NO_SATSIM=1` to simulate a machine without satsim).
- satsim: sibling checkout `..\wsw-satsim` on branch `nasa-plan-16-satsim` (commit 33b1c46 at start). The shared
  twin answers (`python ..\wsw-satsim\scripts\twin_ctl.py status`: ready, all endpoints answer, incl.
  bno055_i2c and bno055_uart). This repo never stops it; state-changing tests use an in-process private twin.
- NASA sources (read-only): `..\nasa_repos` has nasa/gunns, nasa/muscat, nasa/COTS-Star-Tracker,
  nasa-itc/generic_adcs, nasa/libSPRITE, and (fetched by PLAN 15) nasa-itc/42, nasa/giant, nasa/jeod,
  nasa/simupy-flight, nasa/trick. Prebuilt oracle harnesses from PLAN 15: `..\tools\nasa_oracles\build\
  dcmkit_harness.exe` (42) and `gunns_euler_harness.exe` (GUNNS).
