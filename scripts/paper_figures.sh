#!/bin/bash
# Reproduce the paper's figures (arXiv:2609.12665, Figs. 1-11) from the runs, in the draft's
# layouts, with omega/omega_D on the frequency axes and the first phonon omega_0 marked.
#   scripts/paper_figures.sh summaries   is_summary.py for every finished run set that has no
#                                        (Q=1 also summarises the 128 x 128 re-quench sets)
#                                        results/*.npz yet (heavy: ~25 min per 128 IS at N = 1500)
#   scripts/paper_figures.sh figures     every figure whose inputs exist -> figures/
# Missing inputs are reported with the command that produces them. Run from the repo root in
# the pss conda env. JOBS=4 runs each summary on 4 worker processes. Optional env: EPS (1), FIT ("0.03 0.10" in omega/omega_D), LJ (0; 1 = LJ units)
set -e
cd "$(dirname "$0")/.."
mkdir -p results figures
PY=${PY:-python3}; EPS=${EPS:-1}; FIT=${FIT:-"0.03 0.10"}
X=(--eps $EPS --rho 1.0); [ "${LJ:-0}" = 1 ] && X+=(--lj)
have() { for f in "$@"; do [ -f "$f" ] || { echo "  missing $f"; return 1; }; done; }
done_runs() { [ -n "$(ls $1/t*/DONE 2>/dev/null)" ] && [ -z "$(for d in $1/t*; do [ -f $d/DONE ] || echo x; done)" ]; }

summ() {   # summ OUTPREFIX MODE model:DIRGLOB ...
  local out=$1 mode=$2; shift 2
  for spec in "$@"; do
    local m=${spec%%:*}
    [ -f "${out}_${m}.npz" ] && continue
    echo "== is_summary $out $spec ($mode)"
    $PY analysis/is_summary.py "$out" "$spec" --modes $mode --k 120 --jobs ${JOBS:-1} > "${out}_${m}.log"
  done
}

if [ "$1" = summaries ]; then
  R=runs/rho1.0
  # the Fig. 5 set (trajectories 1-4, all modes) and, when the exponent ensemble exists
  # (trajectories 5-32, scripts/jobs_exponent.sh), the lowest 120 modes of every minimum (ARPACK)
  for m in poly m2 minf; do
    ls -d $R/N1500/$m/t[1-4] >/dev/null 2>&1 && summ results/rho1_N1500 dense "$m:$R/N1500/$m/t[1-4]"
    [ -d $R/N1500/$m/t5 ] && summ results/rho1_N1500low sparse "$m:$R/N1500/$m/t*"
    # the 128 x 128 set only when asked (Q=1) and only once complete (QN minima, default 128 x 128)
    if [ "${Q:-0}" = 1 ] && [ -d $R/N1500/$m/q ]; then
      nq=$(find $R/N1500/$m/q -name 'IS_*.dump' | wc -l)
      if [ "$nq" -ge "${QN:-16384}" ]; then summ results/rho1_N1500q sparse "$m:$R/N1500/$m/q/r*"
      else echo "== skip $m 128 x 128: $nq of ${QN:-16384} minima so far"; fi
    fi
  done
  for N in 3000 4500 6000 12000; do for m in m2 minf; do
    done_runs $R/N$N/$m && summ results/rho1_N$N partial "$m:$R/N$N/$m/t*"; done; done
  for ms in fire cg sd hftn lbfgs; do
    [ -d $R/N1500/minimisers/$ms ] && summ results/min_$ms dense "minf:$R/N1500/minimisers/$ms"; done
  for T in 0.06 0.08 0.2 1.0; do for m in m2 minf; do
    done_runs $R/Tp$T/$m && summ results/Tp${T}_N1500 dense "$m:$R/Tp$T/$m/t*"; done; done
  exit 0
fi
[ "$1" = figures ] || { echo "usage: $0 summaries|figures"; exit 1; }

echo "Figs. 1-2 (potentials)"
$PY analysis/plot_potential.py figures --ext png

echo "Fig. 3 (structure)"
specs=(); for m in poly m2 minf; do
  ls runs/rho1.0/N1500/$m/t*/traj1_snap*.data >/dev/null 2>&1 && specs+=("$m:runs/rho1.0/N1500/$m/t*/traj1_snap*.data"); done
[ ${#specs[@]} -gt 0 ] && $PY analysis/structure.py figures/fig03_structure "${specs[@]}" --every 2

echo "Fig. 4 (Angell plot)"
if [ -d runs/dyn ]; then $PY analysis/plot_dynamics.py figures/fig04_angell.png runs/dyn --panels tau > figures/fig04_angell.txt
else echo "  missing runs/dyn (scripts/dyn_jobs.py -> scripts/make_dyn.sh)"; fi

B=results/rho1_N1500
M3=(); for m in poly m2 minf; do [ -f ${B}_$m.npz ] && M3+=(${B}_$m.npz); done
echo "Figs. 5-7 (modes at N = 1500): ${#M3[@]} model(s)"
if [ ${#M3[@]} -gt 0 ]; then
  $PY analysis/plot_modes.py figures/fig05_pr.png "${M3[@]}" "${X[@]}" --panels PReach --letters > figures/fig05_pr.txt
  $PY analysis/plot_modes.py figures/fig06_dos.png "${M3[@]}" "${X[@]}" --panels F,Fgt,Flt --letters --fitx $FIT > figures/fig06_dos.txt
  M7=(); for m in poly m2 minf; do f=results/rho1_N1500q_$m.npz; [ -f $f ] || f=results/rho1_N1500low_$m.npz
    [ -f $f ] || f=${B}_$m.npz; [ -f $f ] && M7+=($f); done
  $PY analysis/plot_modes.py figures/fig07_scaling.png "${M7[@]}" "${X[@]}" --panels Fgt4,Fgt5 > figures/fig07_scaling.txt
  $PY analysis/exponent_draft.py "${M7[@]}" --rho 1.0 --eps $EPS --nskip 1 --fracs 0.5 0.4 0.3 \
      --out figures/fig07_exponents > /dev/null
fi

echo "Fig. 8 (minimisers)"
S=(); for ms in fire cg sd hftn lbfgs; do f=results/min_${ms}_minf.npz; [ -f $f ] && S+=("$f|$(echo $ms | tr a-z A-Z | sed 's/LBFGS/L-BFGS/')"); done
[ ${#S[@]} -gt 0 ] && $PY analysis/plot_modes.py figures/fig08_minimisers.png "${S[@]}" "${X[@]}" --panels F,Fgt,Flt --letters --colors distinct > figures/fig08_minimisers.txt \
  || echo "  missing results/min_*_minf.npz (scripts/requench.sh, then summaries)"

S=(); for N in 1500 3000 4500 6000 12000; do f=results/rho1_N${N}_minf.npz; [ -f $f ] && S+=("$f|N = $N"); done
echo "Figs. 9-10 (system size): ${#S[@]} size(s)"
if [ ${#S[@]} -gt 0 ]; then
  E=(); for N in 1500 3000 4500 6000 12000; do for m in m2 minf; do
    f=results/rho1_N${N}_$m.npz; [ -f $f ] && E+=("$f|$N|N"); done; done
  for T in 0.06 0.08 0.1 0.2 1.0; do for m in m2 minf; do
    f=results/Tp${T}_N1500_$m.npz; [ "$T" = 0.1 ] && f=${B}_$m.npz; [ -f $f ] && E+=("$f|$T|Tp"); done; done
  $PY analysis/plot_eis.py figures/fig09_eis.png "${E[@]}" --rho 1.0 --relative > figures/fig09_eis.txt
  $PY analysis/plot_modes.py figures/fig10_size.png "${S[@]}" "${X[@]}" --panels F,Fgt,Flt --letters --colors dark2light > figures/fig10_size.txt
  S2=(); for N in 1500 3000 4500 6000 12000; do f=results/rho1_N${N}_m2.npz; [ -f $f ] && S2+=("$f|N = $N"); done
  [ ${#S2[@]} -gt 1 ] && $PY analysis/plot_modes.py figures/fig10b_size_m2.png "${S2[@]}" "${X[@]}" --panels F,Fgt --letters --colors dark2light > figures/fig10b_size_m2.txt
fi

S=(); for T in 0.06 0.08 0.1 0.2 1.0; do
  f=results/Tp${T}_N1500_minf.npz; [ "$T" = 0.1 ] && f=${B}_minf.npz; [ -f $f ] && S+=("$f|T_p = $T"); done
echo "Fig. 11 (parent temperature): ${#S[@]} T_p value(s)"
[ ${#S[@]} -gt 1 ] && $PY analysis/plot_modes.py figures/fig11_tp.png "${S[@]}" "${X[@]}" --panels F,Fgt,Flt --letters --colors blue2red > figures/fig11_tp.txt
echo "done: figures/"
