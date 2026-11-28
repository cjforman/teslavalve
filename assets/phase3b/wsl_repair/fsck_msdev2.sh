#!/bin/bash
# Offline e2fsck of the ms-dev root image from a throwaway WSL2 distro (fsck-tmp) built from the
# ubuntu:24.04 rootfs already exported to D:\WSL\fsck-tmp\rootfs.tar. Inner commands that need
# command substitution live in files, because $(...) does not survive the MSYS -> wsl.exe hop.
say() { echo "$(date +%T) $*"; }
W() { wsl "$@" 2>&1 | tr -d '\r\0'; return "${PIPESTATUS[0]}"; }
export MSYS_NO_PATHCONV=1
VHD='D:\WSL\ms-dev\ext4.vhdx'
TMPD='D:\WSL\fsck-tmp'
SPW=/mnt/c/Users/User/AppData/Local/Temp/claude/D--OneDrive-work-Org-Forman-3DParts/329b755b-2ee3-49ac-85e9-9cd803f9383c/scratchpad
cleanup_tmp() { W --unregister fsck-tmp; rm -rf /d/WSL/fsck-tmp; }

say "guard: nothing running in ms-dev?"
busy=$(W -d ms-dev -u root -- bash -c 'ps -eo comm | grep -cE "^(foamRun|simpleFoam|decomposePar|reconstructPar)$" || true')
if [ "${busy:-0}" != "0" ]; then say "ms-dev busy ($busy solver processes); stopping"; exit 2; fi
if W -l -q | grep -qx fsck-tmp; then say "fsck-tmp already registered; stopping"; exit 2; fi
if ! [ -s /d/WSL/fsck-tmp/rootfs.tar ]; then
  say "export ubuntu:24.04 rootfs (119 MB) to D:\WSL\fsck-tmp\rootfs.tar"
  W -d ms-dev -u root -- bash "$SPW/inner_export.sh" || { say "export failed; stopping"; exit 1; }
fi

uuid=$(W -d ms-dev -u root -- findmnt -n -o UUID / | tr -d ' \n')
say "ms-dev root UUID: [$uuid]"
if ! [[ "$uuid" =~ ^[0-9a-f-]{36}$ ]]; then say "could not read the root UUID; stopping before any change"; exit 2; fi

say "import throwaway distro fsck-tmp"
W --import fsck-tmp "$TMPD" "$TMPD\rootfs.tar" --version 2 || { say "import failed"; exit 1; }
W -d fsck-tmp -u root -- bash -c 'echo FSCK_TMP_OK; e2fsck -V 2>&1 | head -1; uname -r; ls /mnt/c >/dev/null && echo MNT_C_OK'

say "shut WSL down so the image is released (fsck-tmp restarts on the next call)"
W --shutdown; sleep 8
say "attach $VHD bare"
ok=0
for try in 1 2 3 4; do
  if W --mount --vhd "$VHD" --bare; then ok=1; break; fi
  say "attach refused (try $try); waiting 15 s"; sleep 15
done
[ "$ok" = 1 ] || { say "mount failed; removing the throwaway distro, no change to the image"; cleanup_tmp; exit 1; }
sleep 2
dev=$(W -d fsck-tmp -u root -- bash "$SPW/inner_finddev.sh" "$uuid" | tr -d ' \n')
say "ms-dev image is at: [$dev]"
if ! [[ "$dev" =~ ^/dev/sd[a-z]$ ]]; then say "could not identify the attached image; detaching, no changes made"; W --unmount "$VHD"; cleanup_tmp; exit 2; fi
W -d fsck-tmp -u root -- bash "$SPW/inner_info.sh" "$dev"
say "e2fsck -f -y $dev"
t0=$(date +%s)
W -d fsck-tmp -u root -- e2fsck -f -y "$dev"; rc=$?
say "e2fsck exit $rc after $(( ($(date +%s)-t0)/60 )) min"
say "second pass (should be clean)"
W -d fsck-tmp -u root -- e2fsck -fn "$dev" | tail -n 5
say "detach"
W --unmount "$VHD"
say "remove the throwaway distro"
cleanup_tmp
say "boot ms-dev and check"
W -d ms-dev -u root -- bash "$SPW/inner_check.sh"
say "DONE"
