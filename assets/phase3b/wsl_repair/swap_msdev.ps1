# Swap the uncompressed copy in for the ms-dev image, boot, assess the ext4 read-only, test Docker.
$ErrorActionPreference = 'Continue'
function Say($s) { Write-Output ("{0} {1}" -f (Get-Date -Format HH:mm:ss), $s) }
function W($args) { $o = & wsl @args 2>&1; ($o -join "`n") -replace "`0", "" }

$new = 'D:\WSL\ms-dev-new\ext4.vhdx'
$cur = 'D:\WSL\ms-dev\ext4.vhdx'
$old = 'D:\WSL\ms-dev\ext4.compressed-orig.vhdx'

Say "shutdown"; wsl --shutdown; Start-Sleep 3
if (-not (Test-Path $new)) { Say "no copy at $new; stopping"; exit 2 }
Say "swap files"
Rename-Item -Path $cur -NewName (Split-Path $old -Leaf)
Move-Item -Path $new -Destination $cur
Get-ChildItem D:\WSL\ms-dev | Select-Object Name, @{n='GB';e={[math]::Round($_.Length/1GB,1)}}, Attributes | Format-Table -AutoSize

Say "boot on the new image"
W @('-d','ms-dev','-u','root','--','bash','-c','echo BOOT_OK; mount | grep " / "; dmesg | grep -iE "EXT4|remount|I/O error" | tail -n 4; df -h / | tail -n 1; systemctl is-active docker')
Say "read-only e2fsck assessment of the mounted root (expect a few live-fs complaints at most)"
$t0 = Get-Date
W @('-d','ms-dev','-u','root','--','bash','-c','dev=$(findmnt -n -o SOURCE /); echo root device $dev; e2fsck -fn $dev 2>&1 | tail -n 25')
Say ("e2fsck done after {0:N1} min" -f ((Get-Date)-$t0).TotalMinutes)
Say "docker test (writes containerd metadata, the op that failed before)"
W @('-d','ms-dev','-u','root','--','docker','run','--rm','ghcr.io/cjforman/ms-cfd:0.1.0','bash','-c','echo CONTAINER_OK; for f in /opt/ms/env.d/*.sh; do . $f; done; echo WM_PROJECT_VERSION=$WM_PROJECT_VERSION; for t in gmshToFoam foamRun simpleFoam checkMesh foamDictionary postProcess decomposePar reconstructPar mpirun; do printf "%-16s %s\n" $t $(command -v $t || echo MISSING); done; nproc')
Say "root still rw?"; W @('-d','ms-dev','-u','root','--','bash','-c','mount | grep " / " | grep -o "(rw\|(ro"; touch /var/lib/docker/.rw && rm /var/lib/docker/.rw && echo DOCKER_DIR_RW; dmesg | grep -iE "EXT4-fs error|remount|I/O error" | tail -n 3')
Say "DONE"
