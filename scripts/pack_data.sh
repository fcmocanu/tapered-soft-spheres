#!/bin/bash
# Stage the data record for Zenodo: every ensemble summary behind the paper's figures, the Fig. 3 curves and the
# Fig. 4 tau table, under the names the public README uses, plus a SHA-256 manifest. Copies only; nothing is uploaded.
#   P=results/cluster/preprint PS=results/cluster/cg/preprint FIG3=figures/paper_ours FIG4=figures/fig04_final.txt \
#     scripts/pack_data.sh STAGE
# STAGE/data/fire/  preprint_*.npz from P (FIRE minima: Fig. 8, and the FIRE versions of the other sets)
# STAGE/data/cg/    preprint_*.npz from PS (CG minima: Figs. 5-7, 9-11)
# STAGE/data/       fig03.npz, fig03_IS.npz, fig04_tau.txt;  STAGE/data_v1.tar (what goes to Zenodo)
set -eu
cd "$(dirname "$0")/.."
S=${1:?usage: $0 STAGE_DIR}
P=${P:-results/cluster/preprint}; PS=${PS:-results/cluster/cg/preprint}
FIG3=${FIG3:-figures/paper_ours}; FIG4=${FIG4:-figures/fig04_final.txt}
mkdir -p $S/data/fire $S/data/cg
cp -p ${P}_*.npz $S/data/fire/
cp -p ${PS}_*.npz $S/data/cg/
cp -p $FIG3/fig03.npz $FIG3/fig03_IS.npz $S/data/
cp -p $FIG4 $S/data/fig04_tau.txt
(cd $S && find data -type f ! -name SHA256SUMS | sort | xargs sha256sum > data/SHA256SUMS && tar cf data_v1.tar data)
echo "fire: $(ls $S/data/fire | wc -l) files, cg: $(ls $S/data/cg | wc -l) files"
du -sh $S/data/fire $S/data/cg $S/data_v1.tar
