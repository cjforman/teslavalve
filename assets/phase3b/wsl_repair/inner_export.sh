#!/bin/bash
# Export the ubuntu:24.04 rootfs from the local Docker store to D:\WSL\fsck-tmp\rootfs.tar.
mkdir -p /mnt/d/WSL/fsck-tmp
cid=$(docker create ubuntu:24.04) || exit 1
docker export "$cid" -o /mnt/d/WSL/fsck-tmp/rootfs.tar; rc=$?
docker rm "$cid" >/dev/null
ls -la /mnt/d/WSL/fsck-tmp
exit $rc
