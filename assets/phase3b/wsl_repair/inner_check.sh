#!/bin/bash
echo BOOT_OK
mount | grep " / " | grep -o "(rw\|(ro"
echo "dmesg ext4 complaints: $(dmesg | grep -ciE 'EXT4-fs error|with errors|remount.*read-only')"
dmesg | grep -iE "EXT4-fs error|remount|I/O error|with errors" | tail -n 3
echo "docker: $(systemctl is-active docker)"
docker run --rm alpine:3 echo CONTAINER_OK
