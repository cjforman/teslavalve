# Phase 3b artefacts (3D OpenFOAM cross-check of r2-0004, 2026-10-31)

- `run_drivers/`: the shell drivers that ran the OpenFOAM cases through `tools/of3d.py`
  (3D Re 400/200 both ways; 2D w/24 control; 2D w/48 mesh check; 2D Re 200).
- `of3d_card.json`: the `--of3d` input used for `tools/phase5_card.py`.
- `wsl_repair/`: the scripts that swapped in the uncompressed `ext4.vhdx` and ran the
  offline e2fsck from a throwaway WSL2 distro, with the e2fsck log. See
  `docs/PHASE3B_REPORT.md` section 5.
