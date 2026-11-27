#!/bin/bash
# Self-contained check of the three pair styles against the Python reference.
# Usage (from the repo root or tests/):  LMP=/path/to/lmp tests/check_forces.sh
set -e
cd "$(dirname "$0")"
: "${LMP:?set LMP to the lammps binary}"
mkdir -p run
python3 ../tools/init_config.py 500 11 run/init.data --rho 1.0 --base 0 > /dev/null
for m in poly:lj/polysoft m2:lj/msoft minf:lj/expsoft; do
  name=${m%%:*}; style=${m#*:}
  $LMP -in in.force -var data run/init.data -var style $style -var out run/dump_$name.txt \
       -log run/log.force_$name -screen none
done
python3 test_forces.py
