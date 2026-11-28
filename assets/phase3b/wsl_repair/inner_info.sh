#!/bin/bash
echo "== lsblk"; lsblk -dn -o NAME,SIZE,MOUNTPOINTS
echo "== blkid $1"; blkid "$1"
echo "== dumpe2fs"; dumpe2fs -h "$1" 2>/dev/null | grep -E 'Filesystem UUID|Filesystem state|Last mounted|Mount count|Errors behavior|Lifetime writes|Block count|Last checked'
