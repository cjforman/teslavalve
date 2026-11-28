#!/bin/bash
# $1 = ext4 UUID of the ms-dev root. Prints the unmounted block device carrying it, or nothing.
want="$1"
for d in /dev/sd?; do
  u=$(blkid -s UUID -o value "$d" 2>/dev/null)
  m=$(lsblk -dn -o MOUNTPOINTS "$d" 2>/dev/null | tr -d ' ')
  if [ "$u" = "$want" ] && [ -z "$m" ]; then echo "$d"; fi
done | tail -n 1
