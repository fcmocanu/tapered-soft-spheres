#!/bin/bash
# Write runs/jobs_preprint_tp.txt: Fig. 11 (F vs T_p, m = inf) in the preprint's convention (diameters NOT
# rescaled, number density 1, N = 1500). T_p = 0.1 comes from jobs_preprint.sh (runs/preprint/N1500).
# 4 trajectories x 32 snapshots per T_p = 128 parents, one quench each. The preprint's Fig. 11 may be 128 x 128
# (Felix, 30 Sep): the replicas are a second step on these parents, one job list per T_p (printed at the end):
#   ROOT=runs/preprint/Tp<T> TP=<T> MODELS=minf scripts/jobs_requench.sh
# ~170 core-hours per T_p for m = inf (as at T_p = 0.1), ~680 for all four; lists are replica-ordered, so running
# the four side by side grows all T_p evenly and any interim 128 x r set is usable.
# Equilibration and spacing from the swap tau_alpha in the preprint convention, as in jobs_night2.sh:
#   TEQ = max(600, 10 tau), TSEP = max(100, 2 tau)
# Default tau (m = inf, preprint convention): 0.06 -> 740 (digitised preprint Fig. 4), 0.08 -> 104 (preprint;
# our rho = 1.0199 test gave 91). Override with the measured values from runs/dyn_preprint, e.g.
#   TAU006=700 TAU008=95 scripts/jobs_preprint_tp.sh
# (T_p = 0.2 and 1.0 have tau < 10: the floors apply.)
# Cost, m = inf (~0.5 s per tau incl. swap, ~1 h of FIRE per 32 quenches): T_p = 0.06 ~8.5 h per trajectory
# (~34 core-hours), 0.08 ~2 h (~8), 0.2 and 1.0 ~1.5 h (~6 each): ~55 core-hours, longest first.
# MODELS="minf m2" adds m = 2 (only for a T_p panel in Fig. 9, which the preprint does not have): m2 tau at 0.06 is
# ~4400, i.e. ~45 h per trajectory (~180 core-hours) - not planned.
# Seeds: 83000 + 1000 i(T) + 10 t (+500 for m2), so trajectory and quench seeds never repeat across sets.
# Output runs/preprint/Tp<T>/<model>/t<k>. Summaries and figure: scripts/preprint_figures.sh.
cd "$(dirname "$0")/.."
J=runs/jobs_preprint_tp${MODELS:+_${MODELS// /_}}.txt; mkdir -p runs; : > $J
tau() {  # model T -> tau_alpha (swap, preprint convention)
  case $1:$2 in
    minf:0.06) echo ${TAU006:-740};;  minf:0.08) echo ${TAU008:-104};;
    m2:0.06)   echo ${TAU006_M2:-4400};; m2:0.08) echo ${TAU008_M2:-147};;
    *) echo 1;;
  esac
}
i=0
for T in 0.06 0.08 0.2 1.0; do          # longest first
  i=$((i + 1))
  for m in ${MODELS:-minf}; do
    ta=$(tau $m $T)
    teq=$(( 10 * ta > 600 ? 10 * ta : 600 )); tsep=$(( 2 * ta > 100 ? 2 * ta : 100 ))
    for t in 1 2 3 4; do
      echo "NORESCALE=1 MAXITER=200000 scripts/make_is_ckpt.sh $m 1500 $T 1 32 $tsep $teq runs/preprint/Tp$T/$m/t$t $((83000 + 1000 * i + 10 * t + $([ $m = m2 ] && echo 500 || echo 0)))" >> $J
    done
  done
done
echo "$(grep -c . $J) jobs in $J"
echo "then, per T_p (after the parents exist; 128 x 128):"
for T in 0.06 0.08 0.2 1.0; do
  echo "  ROOT=runs/preprint/Tp$T TP=$T MODELS=minf MS=fire scripts/jobs_requench.sh   # -> runs/jobs_requench_preprint_Tp${T}_fire.txt"
done
