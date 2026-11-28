# TeslaValve: project instructions for Claude

- The plan is `PLAN.md`. Work is phased with review gates: finish a phase,
  report what changed and what was verified with the numbers, then stop and
  wait for "proceed". Commit only when asked.
- Code lives here, `D:\Source\TeslaValve` (local git). Parts go to the parts
  folder `D:\OneDrive\work\Org\Forman\3DParts\tesla_valve\` and never into
  git. Edwin (`D:\Source\Edwin`) and the other repos under `D:\Source` are
  used, never edited.
- Conda env `teslavalve`, conda-forge only (`-c conda-forge
  --override-channels`); no pip without asking. From MSYS bash prepend its
  folders to PATH for each command (a bare `python` exits 127 with no output
  otherwise):

  ```bash
  _ENV=/c/Users/User/.conda/envs/teslavalve
  export PATH="$_ENV:$_ENV/Library/bin:$_ENV/Library/usr/bin:$_ENV/Scripts:$PATH"
  ```

- Edwin commands run from `D:\Source\Edwin` with the `printagent` env the same
  way. Never start a print without the user's explicit yes in the
  conversation and `--timelapse`; the user prints through `/part`. Report
  every command sent to the printer.
- RunPod: plan and price first; nothing billable is created without the
  user's explicit yes to a named GPU type, hourly price and spend cap.
- Validation results are reported as measured, including disagreements with
  the literature; nothing is tuned to hit a published number.
