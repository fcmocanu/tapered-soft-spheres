#!/bin/bash
# Thread 2: every preprint figure (arXiv:2609.12665, Figs. 1-11; Figs. 1-2 need no data) from OUR runs in the PREPRINT convention
# (diameters not rescaled, runs/preprint and runs/dyn_preprint), and the check against the original data.
#   scripts/preprint_figures.sh summaries   is_summary.py for every finished preprint-convention run set that has
#                                           no results/preprint_*.npz yet (skips sets still running)
#   scripts/preprint_figures.sh figures     every figure whose inputs exist -> figures/preprint/
#   scripts/preprint_figures.sh compare     compare_original.py for every (ours, original) pair that exists
#                                           -> figures/preprint/compare.md
# Axes as in the preprint by default (omega in LJ units, eps = 2e-3); the paper's figures are LJ=0 EPS=1
# (omega/omega_D, eps = 1: modes on more than about two particles; Felix, 16 Oct) in figures/<OUT>_ours/. Near-floor
# checks: EPS=2floor (2x the momentum floor of each N, 2.7e-3 at N = 1500; a fixed 2e-3 is 12x the floor at N = 12000)
# or EPS=floor+1.3347e-3 (the floor plus a fixed 1.3e-3: = 2floor at N = 1500, 1.5e-3 at N = 12000). JOBS (4) = worker processes per summary
# (count them in the ~10-process budget).
#
# Summaries (prefix results/preprint_...; which diagonalisation, see status "Diagonalisation"):
#   N1500_<m>        runs/preprint/N1500/<m>/t*        dense   Figs. 3 (via plot_fig3), 5, 9 (N = 1500)
#   N1500q_<m>       runs/preprint/N1500/<m>/q/r*      sparse  (lowest 117 non-zero modes) Figs. 6, 7, exponent
#   min_<ms>_minf    runs/preprint/N1500/minimisers/<ms> dense, or q_<ms>/r* sparse when the 128 x 128 set exists  Fig. 8
#   N<N>_minf        runs/preprint/N<N>/minf/t*        none    Fig. 9 (energies)
#   N<N>modes_minf   same minima                       partial (lowest 10 %) for N <= 6000; sparse with
#                                                      k = 3N/SPARSE_DIV (default 3N/30 = 1200 at N = 12000) for N = 12000,
#                                                      which avoids the ~12 GB dense matrix (F then covers omega <~ 2)  Fig. 10
#   Tp<T>_N1500_minf runs/preprint/Tp<T>/minf/t*       dense   Fig. 11 (T_p = 0.1 is N1500_minf)
#   Tp<T>q_N1500_minf runs/preprint/Tp<T>/minf/q/r*    sparse k = 120, 128 x 128  Fig. 11 (T_p = 0.1 is N1500q_minf)
#   N<N>scan_minf    cluster chains N<N>/minf/qc/r*, 128 x R, sparse k = N/10  Figs. 9, 10 (scripts/jobs_summaries.sh, not here)
#   N<N>scan_<m>     m2, poly: the same, energies only (--modes energy)       Fig. 9 (scripts/jobs_summaries.sh, not here)
# Originals (for `compare`): results/orig_<same name>.npz, written with tools/make_npz.py from the preprint's files
# (e.g. orig_N1500q_m2.npz, orig_min_cg_minf.npz, orig_N3000modes_minf.npz, orig_Tp0.06_N1500_minf.npz).
set -e
cd "$(dirname "$0")/.."
EXT=${EXT:-pdf}; PY=${PY:-python3}; EPS=${EPS:-2e-3}; LJ=${LJ:-1}; JOBS=${JOBS:-4}; SPARSE_DIV=${SPARSE_DIV:-30}
# EXT (pdf) is the figure format (png for quick looks; Fig. 3 always writes both).
# RUNS / P / OUT override the run root, the summary prefix and the figure folder, e.g. for the cluster summaries copied
# back to the workstation: P=results/cluster/preprint OUT=figures/cluster scripts/preprint_figures.sh figures
# PS (default P) is the summary prefix of the spectra figures 5-7, 9-11, e.g. the CG chain sets (Felix, 13 Oct:
# CG minima for the spectra, no crop; Fig. 9 from CG since 18 Oct, PE=$P for FIRE; Fig. 8 stays on P):
#   P=results/cluster/preprint PS=results/cluster/cg/preprint OUT=figures/paper LJ=0 EPS=1 CROP_AT=0 scripts/preprint_figures.sh figures
R=${RUNS:-runs/preprint}; P=${P:-results/preprint}; PS=${PS:-$P}
OUT=${OUT:-figures/preprint}; [ "$LJ" = 1 ] || OUT=${OUT}_ours
mkdir -p results $OUT
X=(--eps $EPS --rho 1.0); [ "$LJ" = 1 ] && X+=(--lj)
# our F figures (6, 10, 11) start at 1e-3 omega_D (Felix, 13 Oct, 19:10), so they show the F_< step at ~2.5e-3
# omega_D: rattlers of FIRE/SD quenches stopped by MAXITER pile up there. CROP_AT=0: no limit (CG sets have no step).
# Fig. 8 (minimisers) is never cropped: it shows that step, FIRE/SD against CG/L-BFGS (Felix, 13 Oct, 23:09)
CROP_AT=${CROP_AT:-1e-3}
CROP=(); [ "$LJ" = 1 ] || [ "$CROP_AT" = 0 ] || CROP=(--xlim $CROP_AT 0.4)
# F, F_> and F_< divided by all non-zero modes (as the preprint's figures) and drawn on one y axis, the same in Figs. 6,
# 8, 10 and 11 (Felix, 13 Oct): every set there has ~7e7 modes (128 x 128 at N = 1500, 128 x R at larger N), so the
# curves start near 3 modes / 7e7 = 4e-8. LJ=1: plot_modes.py's default (the decade below each figure's 3rd mode).
YL=(); [ "$LJ" = 1 ] || YL=(--ylim 1e-8 0.2)
MODELS3="poly m2 minf"

complete() {   # every trajectory directory of a set has DONE
  local d; ls -d $1/t* >/dev/null 2>&1 || return 1
  for d in $1/t*; do [ -f $d/DONE ] || return 1; done
}
nmin() { find $1 -name 'IS_*.dump' 2>/dev/null | wc -l; }
summ() {       # summ PREFIX MODEL "is_summary options" DIRGLOB
  local out=$1 m=$2 opt=$3 glob=$4
  [ -f "${out}_${m}.npz" ] && return 0
  echo "== is_summary ${out}_$m ($opt): $glob"
  $PY analysis/is_summary.py "$out" "$m:$glob" $opt --jobs $JOBS > "${out}_${m}.log"
}

if [ "$1" = summaries ]; then
  for m in $MODELS3; do
    complete $R/N1500/$m && summ ${P}_N1500 $m "--modes dense" "$R/N1500/$m/t*"
    # 128 x 128: only when every replica of every parent is there (QN, default 16384)
    if [ -d $R/N1500/$m/q ]; then n=$(nmin $R/N1500/$m/q)
      if [ "$n" -ge "${QN:-16384}" ]; then summ ${P}_N1500q $m "--modes sparse --k 120" "$R/N1500/$m/q/r*"
      else echo "== skip ${P}_N1500q_$m: $n of ${QN:-16384} minima"; fi; fi
  done
  for ms in fire cg sd hftn lbfgs; do
    Q=q_$ms; [ $ms = fire ] && Q=q              # jobs_requench.sh writes FIRE replicas to q/
    if [ -d $R/N1500/minf/$Q ] && [ "$(nmin $R/N1500/minf/$Q)" -ge "${QN:-16384}" ]; then
      summ ${P}_min_$ms minf "--modes sparse --k 120" "$R/N1500/minf/$Q/r*"
    elif [ -d $R/N1500/minimisers/$ms ] && [ "$(nmin $R/N1500/minimisers/$ms)" -ge 128 ]; then
      summ ${P}_min_$ms minf "--modes dense" "$R/N1500/minimisers/$ms"
    fi
  done
  for N in 3000 4500 6000 12000; do
    complete $R/N$N/minf || continue
    summ ${P}_N$N minf "--modes none" "$R/N$N/minf/t*"
    if [ $N -le 6000 ]; then summ ${P}_N${N}modes minf "--modes partial --frac 0.1" "$R/N$N/minf/t*"
    else JOBS=1 summ ${P}_N${N}modes minf "--modes sparse --k $((3 * N / SPARSE_DIV))" "$R/N$N/minf/t*"; fi
  done
  for T in 0.06 0.08 0.2 1.0; do
    complete $R/Tp$T/minf && summ ${P}_Tp${T}_N1500 minf "--modes dense" "$R/Tp$T/minf/t*"
    if [ -d $R/Tp$T/minf/q ]; then n=$(nmin $R/Tp$T/minf/q)     # 128 x 128 (QN minima, default 16384)
      if [ "$n" -ge "${QN:-16384}" ]; then summ ${P}_Tp${T}q_N1500 minf "--modes sparse --k 120" "$R/Tp$T/minf/q/r*"
      else echo "== skip ${P}_Tp${T}q_N1500_minf: $n of ${QN:-16384} minima"; fi; fi
  done
  exit 0
fi

if [ "$1" = compare ]; then
  C=$OUT/compare.md; : > $C
  pairs=()
  add() {     # both present -> compare; ours only -> say which original is missing; neither -> silent
    if [ -f "$1" ] && [ -f "$2" ]; then pairs+=("$1=$2|$3")
    elif [ -f "$1" ]; then echo "  $3: no original ($2; tools/make_npz.py)"; fi; }
  for m in $MODELS3; do
    add ${P}_N1500q_$m.npz results/orig_N1500q_$m.npz "Figs. 6-7, $m, 128 x 128"
    add ${P}_N1500_$m.npz results/orig_N1500_$m.npz "Fig. 5, $m, 128 x 1"
  done
  for ms in fire cg sd hftn lbfgs; do add ${P}_min_${ms}_minf.npz results/orig_min_${ms}_minf.npz "Fig. 8, $ms"; done
  for N in 3000 4500 6000 12000; do
    add ${P}_N${N}_minf.npz results/orig_N${N}_minf.npz "Fig. 9, N = $N (energies)"
    add ${P}_N${N}modes_minf.npz results/orig_N${N}modes_minf.npz "Fig. 10, N = $N"
    add ${P}_N${N}scan_minf.npz results/orig_N${N}modes_minf.npz "Fig. 10, N = $N, 128 x R (cluster)"
  done
  for T in 0.06 0.08 0.2 1.0; do
    add ${P}_Tp${T}_N1500_minf.npz results/orig_Tp${T}_N1500_minf.npz "Fig. 11, T_p = $T, 128 x 1"
    add ${P}_Tp${T}q_N1500_minf.npz results/orig_Tp${T}q_N1500_minf.npz "Fig. 11, T_p = $T, 128 x 128"; done
  [ ${#pairs[@]} -gt 0 ] && $PY analysis/compare_original.py "${pairs[@]}" --eps $EPS > $C
  echo "${#pairs[@]} pair(s) -> $C"; grep -h "^### \|^Verdict" $C 2>/dev/null | paste - - || true
  exit 0
fi
[ "$1" = figures ] || { echo "usage: $0 summaries|figures|compare"; exit 1; }

echo "Figs. 1-2 (tapering function, potentials)"
$PY analysis/plot_potential.py $OUT --ext $EXT

echo "Fig. 3 (structure: liquid parents; minima in a second figure)"
S=(); I=(); for m in $MODELS3; do
  ls $R/N1500/$m/t*/traj1_snap*.data >/dev/null 2>&1 && S+=("$m:$R/N1500/$m/t*/traj1_snap*.data")
  ls $R/N1500/$m/t*/IS_*.dump >/dev/null 2>&1 && I+=("$m:$R/N1500/$m/t*/IS_*.dump"); done
# without the configurations (workstation), redraw from the curves a CSD3 run saved: copy its fig03.npz, fig03_IS.npz
# into $OUT (Felix, 13 Oct: no Helvetica on CSD3, final figures on the workstation)
for f in fig03 fig03_IS; do
  if [ $f = fig03 ]; then X3=("${S[@]}"); else X3=("${I[@]}"); fi
  if [ ${#X3[@]} -gt 0 ]; then $PY analysis/plot_fig3.py $OUT/$f "${X3[@]}" > $OUT/$f.txt
  elif [ -f $OUT/$f.npz ]; then $PY analysis/plot_fig3.py $OUT/$f --from $OUT/$f.npz > $OUT/$f.txt; fi
done

echo "Fig. 4 (Angell plot)"
# from the tau table (plot_dynamics.py --panels tau output: model rho T kind tau err ...; MD runs and the swap swarms),
# FIG4 (default figures/fig04_tue.txt); state points with error bars, joined by straight lines in 1/T, no spline (Felix)
T4=${FIG4:-figures/fig04_tue.txt}
if [ -f $T4 ]; then $PY analysis/angell_lines.py $OUT/fig04.$EXT $T4 --style linear --plain --points > $OUT/fig04.txt
else echo "  missing tau table $T4 (set FIG4=...)"; fi

M=(); Q=(); for m in $MODELS3; do
  [ -f ${PS}_N1500_$m.npz ] && M+=(${PS}_N1500_$m.npz)
  f=${PS}_N1500q_$m.npz; [ -f $f ] || f=${PS}_N1500_$m.npz; [ -f $f ] && Q+=($f); done
echo "Figs. 5-7 (PR and F; 128 x 128 where done, Fig. 5 then shows its low-omega modes): ${Q[*]}"
if [ ${#M[@]} -gt 0 ]; then
  $PY analysis/plot_modes.py $OUT/fig05.$EXT "${Q[@]}" "${X[@]}" --panels PReach --letters --xlim 4e-3 1.5 --draft-style > $OUT/fig05.txt
  $PY analysis/plot_modes.py $OUT/fig06.$EXT "${Q[@]}" "${X[@]}" "${CROP[@]}" "${YL[@]}" --panels F,Fgt,Flt --letters \
      > $OUT/fig06.txt
  X7=()                     # Fig. 7: the whole filtered spectrum, axes tight to the curves (Felix, 13 Oct, 19:46)
  $PY analysis/plot_modes.py $OUT/fig07.$EXT "${Q[@]}" "${X[@]}" "${X7[@]}" --panels Fgt4,Fgt5 --letters > $OUT/fig07.txt
  $PY analysis/exponent_draft.py "${Q[@]}" --rho 1.0 --eps $EPS --nskip 1 --fracs 0.5 0.4 0.3 \
      --out $OUT/fig07_exponents > /dev/null
fi

S=(); for ms in cg fire lbfgs hftn sd; do f=${P}_min_${ms}_minf.npz
  [ $ms = fire ] && [ ! -f $f ] && f=${P}_N1500q_minf.npz      # cluster: the FIRE chains are the m-inf set of Figs. 6-7
  [ -f $f ] && S+=("$f|$(echo $ms | tr a-z A-Z | sed 's/LBFGS/L-BFGS/')"); done
echo "Fig. 8 (minimisers): ${#S[@]}"
[ ${#S[@]} -gt 0 ] && $PY analysis/plot_modes.py $OUT/fig08.$EXT "${S[@]}" "${X[@]}" "${YL[@]}" --panels F,Fgt,Flt --letters \
  --colors distinct > $OUT/fig08.txt

# Fig. 9 from PE (default PS: the CG minima, as in the paper); PE=$P draws it from the FIRE minima
PE=${PE:-$PS}
E=(); F=(); for m in $MODELS3; do Em=(); for N in 1500 3000 4500 6000 12000; do
  e1=${PE}_N${N}_$m.npz; f=${PE}_N${N}scan_$m.npz                  # 128 x R (cluster, jobs_summaries.sh) where it exists
  c=$f; [ $N = 1500 ] && c=${PE}_N1500q_$m.npz                     # Fig. 9: E_IS of the 128 x R chain minima where done
  e=$e1; [ -f $c ] && e=$c
  [ -f $e ] && Em+=("$e|$N|N")
  [ $m = minf ] || continue                                        # Fig. 10: m = inf only, from PS
  f=${PS}_N${N}scan_$m.npz
  if [ ! -f $f ]; then f=${PS}_N${N}modes_minf.npz; [ $N = 1500 ] && f=${PS}_N${N}_$m.npz; fi
  [ -f $f ] && F+=("$f|$N"); done
  # Fig. 9 is m = inf only, as in the preprint (Felix, 15 Oct); FIG9="poly m2 minf" adds the other models on the same
  # absolute axis (each needs all 5 sizes; plot_eis.py --relative shifts each model to its own N = 1500 median)
  case " ${FIG9:-minf} " in *" $m "*)
    if [ ${#Em[@]} = 5 ] || [ $m = minf ]; then E+=("${Em[@]}"); else echo "  Fig. 9: $m at ${#Em[@]} of 5 sizes, left out"; fi;;
  esac
done
echo "Fig. 9 (E_IS vs N): ${E[*]%%|*}; Fig. 10 (F vs N): ${F[*]%%|*}"
q=$(printf '%s\n' "${E[@]}" | grep -cE 'scan_|N1500q_' || true)
[ "$q" -gt 0 ] && [ "$q" -lt ${#E[@]} ] && echo "  WARNING: Fig. 9 mixes 128 x R and 128 x 1 sets ($q of ${#E[@]} are 128 x R)"
q=$(printf '%s\n' "${F[@]}" | grep -c 'scan_' || true)
[ "$q" -gt 0 ] && [ "$q" -lt ${#F[@]} ] && echo "  WARNING: Fig. 10 mixes 128 x R and 128 x 1 sets ($q of ${#F[@]} are 128 x R)"
[ ${#E[@]} -gt 0 ] && $PY analysis/plot_eis.py $OUT/fig09.$EXT "${E[@]}" --rho 1.0 > $OUT/fig09.txt
[ ${#F[@]} -gt 1 ] && $PY analysis/plot_modes.py $OUT/fig10.$EXT "${F[@]}" "${X[@]}" "${CROP[@]}" "${YL[@]}" --panels F,Fgt,Flt --letters --colors rocket:0.1:0.8 \
    > $OUT/fig10.txt

S=(); for T in 0.06 0.08 0.1 0.2 1.0; do       # 128 x 128 where it exists (for every T_p, or the mix is flagged below)
  f=${PS}_Tp${T}q_N1500_minf.npz; [ $T = 0.1 ] && f=${PS}_N1500q_minf.npz
  if [ ! -f $f ]; then f=${PS}_Tp${T}_N1500_minf.npz; [ $T = 0.1 ] && f=${PS}_N1500_minf.npz; fi
  [ -f $f ] && S+=("$f|$T"); done
echo "Fig. 11 (F vs T_p): ${#S[@]}: ${S[*]%%|*}"
q=$(printf '%s\n' "${S[@]}" | grep -cE 'q_N1500|N1500q_' || true)
[ "$q" -gt 0 ] && [ "$q" -lt ${#S[@]} ] && echo "  WARNING: Fig. 11 mixes 128 x 128 and 128 x 1 sets ($q of ${#S[@]} are 128 x 128)"
[ ${#S[@]} -gt 1 ] && $PY analysis/plot_modes.py $OUT/fig11.$EXT "${S[@]}" "${X[@]}" "${CROP[@]}" "${YL[@]}" --panels F,Fgt,Flt --letters --colors blue2red \
    > $OUT/fig11.txt
echo "done: $OUT/"
