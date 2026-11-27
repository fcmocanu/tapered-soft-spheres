"""Shared plotting and ensemble tools for the pss figures.

Import from the analysis scripts (or a notebook):
    import figlib as fl
    fl.style()
    e = fl.Ensemble("rho1_N1500_m2.npz")          # is_summary.py output; omega/omega_D
    F, lo, hi = e.cumulative(w)                    # F_>(omega), eps = 1, bootstrap band (which="all"|"gt"|"lt")
    a, da = e.fit(0.03, 0.10)                      # exponent of F_> (D exponent = a - 1)
    e = fl.Ensemble(..., reduced=False)            # same in LJ units

Command line: print omega_D, c_T, omega_0 and the moduli of is_summary ensembles
(the wD argument of local_fields.py, mode_contacts.py, stress_stiffness.py):
    python3 analysis/figlib.py info rho1_N1500_m2.npz rho1_N1500_minf.npz [--rho 1.0]

Conventions
- Paper notation: F (all modes), F_> (PR*N - 1 > eps), F_< (PR*N - 1 <= eps), all three divided by
  the number of non-zero modes (3N - 3 per minimum), as in the preprint's figures, so F = F_< + F_>
  (norm="set" divides F_> and F_< by their own set sizes instead, Eq. (8) as printed in the preprint);
  paper: eps = 1 (Felix, 16 Oct); near-floor checks eps_value('2floor', N) (2x the floor, 2.7e-3 at N = 1500) or 'floor+<d>'.
- Frequencies in units of the Debye frequency of the ensemble's own mean moduli by default
  (reduced=False gives LJ units, the paper's original axes):
  omega_D = (6 pi^2 rho)^(1/3) c_D,  3/c_D^3 = 1/c_L^3 + 2/c_T^3,
  c_T = sqrt(G/rho), c_L = sqrt((K + 4G/3)/rho)   (unit mass).
- First transverse phonon omega_0 = 2 pi c_T / L.
- Dynamics: tau_alpha from F_s(q, tau_alpha) = 1/e, plotted against 1/T (paper's Fig. 4);
  across densities, the reduced tau_alpha rho^(1/3) T^(1/2).
"""
import glob
import os
import re
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
try:
    from .parents import parent_label  # noqa: F401  (re-exported)
except ImportError:
    from parents import parent_label  # noqa: F401

# ------------------------------------------------------------------ style
COLORS = {"m2": "#d95f02", "minf": "#7570b3", "poly": "#1b9e77"}     # Dark2, as the draft's Figs. 2-4 (Felix, 13 Oct)
LABELS = {"m2": r"$m = 2$", "minf": r"$m = \mathsf{\infty}$", "poly": r"$m = 2$ (poly)"}     # draft label, every figure (Felix)
DARK2 = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"]
GREY, INK = "#55554f", "#1a1a19"
LINESTYLES = {"solid": "-", "-": "-", "dashed": (0, (4, 2)), "--": (0, (4, 2)),
              "dotted": (0, (1.2, 1.8)), ":": (0, (1.2, 1.8)), "dashdot": (0, (4, 1.5, 1, 1.5))}
MARKERS = ["o", "s", "^", "D", "v", "P"]


# Paper figures are drawn at the size they are printed (Felix, 13 Oct): one JCP column wide, golden-ratio panels,
# 9 pt Helvetica (Arial if Helvetica is not installed), fonts embedded as TrueType in the PDF.
COLUMN_W = 3.37                      # JCP single column, 8.5 cm, in inches
GOLDEN = (1 + 5 ** 0.5) / 2          # panel width / height
FONT = 9                             # pt; tick labels and legends one point smaller
SANS = ("Helvetica", "Arial")
# Helvetica's infinity is a text glyph centred on the digits, 0.1 em above the "=", so "m = inf" looks lifted (Felix,
# 13 Oct). Labels write \mathsf{\infty} and style() points mathtext.sf at the first of these whose infinity sits on
# the "=" (with any other main font, mathtext.sf stays that font and nothing changes)
INF_FONTS = ("Liberation Sans", "DejaVu Sans")


# Width/weight cuts that carry the plain family name: Helvetica Compressed and Helvetica Rounded call themselves
# "Helvetica", and matplotlib reads "compressed" as normal width, so they tie with Helvetica.ttf and whichever file
# it finds first wins (Felix's workstation, 13 Oct).
CUTS = ("compressed", "condensed", "narrow", "rounded", "light", "thin", "black", "heavy")


def _cut(entry):
    from matplotlib.ft2font import FT2Font
    try:
        ps = FT2Font(entry.fname).postscript_name
    except Exception:
        ps = ""
    return any(c in f"{os.path.basename(entry.fname)} {ps}".lower() for c in CUTS)


def sans():
    """The first of SANS that matplotlib can embed (TrueType/OpenType); otherwise a stand-in, with a warning.
    Same-name cuts of the chosen family (CUTS) are dropped for this process, so it resolves to the plain face."""
    from matplotlib import font_manager
    fm = font_manager.fontManager
    have = {f.name for f in fm.ttflist}
    for f in SANS + ("Liberation Sans", "DejaVu Sans"):
        if f in have:
            if f not in SANS:
                warnings.warn(f"neither {' nor '.join(SANS)} is installed, using {f} "
                              "(Ubuntu: sudo apt install ttf-mscorefonts-installer, then rm -r ~/.cache/matplotlib)")
            keep = [e for e in fm.ttflist if not (e.name == f and _cut(e))]
            if len(keep) < len(fm.ttflist):
                fm.ttflist = keep
                fm._findfont_cached.cache_clear()
            return f
    return "DejaVu Sans"


def style():
    f = sans()
    from matplotlib import font_manager
    have = {e.name for e in font_manager.fontManager.ttflist}
    sf = next((g for g in INF_FONTS if g in have), "DejaVu Sans") if f == "Helvetica" else f
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [f], "font.size": FONT,
                         "axes.labelsize": FONT, "axes.titlesize": FONT, "legend.fontsize": FONT - 1,
                         "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1,
                         "mathtext.fontset": "custom", "mathtext.rm": f, "mathtext.sf": sf,      # sf: the infinity only
                         "mathtext.it": f + ":italic", "mathtext.bf": f + ":bold",
                         "mathtext.cal": "cmsy10",                          # \mathcal{F} as in the LaTeX text
                         "pdf.fonttype": 42, "ps.fonttype": 42,             # TrueType, not Type 3
                         "axes.linewidth": 0.8, "lines.linewidth": 1.2, "lines.markersize": 4,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6,
                         "ytick.minor.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
                         "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
                         "axes.edgecolor": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black", "axes.grid": False})


def clean(axes):
    for ax in np.atleast_1d(axes):
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)


PANEL_W, PANEL_H = COLUMN_W, COLUMN_W / GOLDEN     # one panel of the single-column figures


def panels(n, cols=False, sharex=True, w=PANEL_W, h=PANEL_H):
    """Figure with n panels in the draft's layout: stacked vertically in one column (shared x,
    x label on the bottom panel only), or side by side with cols=True (for slides / quick looks).
    Returns fig, list of axes."""
    if cols:
        fig, ax = plt.subplots(1, n, figsize=(w * n, h + 0.6), squeeze=False)
    else:
        fig, ax = plt.subplots(n, 1, figsize=(w, h * n), squeeze=False, sharex=sharex)
    return fig, list(ax.ravel())


def tight(fig):
    """tight_layout with a thin outer margin (pad = 0.3 font size, ~0.04 in; the default leaves ~0.13 in on every
    side): the page keeps its print width, so LaTeX needs no scaling, and the axes grow into the space. Two passes:
    the first can measure the axis labels where they sat before the layout (Fig. 2's y label ended off the page)."""
    for _ in range(2):
        fig.tight_layout(pad=0.3)


def letter(ax, k, x=0.02):
    ax.text(x, 0.98, f"({chr(97 + k)})", transform=ax.transAxes, ha="left", va="top", fontsize=FONT)


def plain_log_ticks(axis, ticks):
    """Log axis labelled with plain numbers at `ticks` (e.g. 5, 10, 20, 50)."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    axis.set_minor_formatter(NullFormatter())


def palette(name, k):
    """k colours sampled evenly from colormap NAME, or from [lo, hi] of it with NAME:lo:hi (e.g. rocket:0.1:0.8),
    or at given points with NAME@v1,v2,... (e.g. to skip the pale middle of a diverging map).
    seaborn (rocket, mako, ...) and cmweather (SCook18, balance, ...) register their colormaps when imported."""
    import importlib
    import matplotlib
    spec, _, at = name.partition("@")
    name, *r = spec.split(":")
    lo, hi = (float(v) for v in r) if r else (0.0, 1.0)
    vals = [float(v) for v in at.split(",")] if at else np.linspace(lo, hi, k)
    if len(vals) != k:
        raise ValueError(f"{len(vals)} colormap points for {k} ensembles")
    for mod in ("seaborn", "cmweather"):
        if name not in matplotlib.colormaps:
            try:
                importlib.import_module(mod)
            except ImportError:
                pass
    if name not in matplotlib.colormaps:
        raise ValueError(f"unknown colormap {name!r} (rocket needs seaborn, the weather maps cmweather)")
    return [matplotlib.colormaps[name](v) for v in vals]


def ticks125(axis, lo, hi):
    """Plain-number log ticks at 1, 2, 5 x 10^k within [lo, hi]: on an axis spanning one or two decades
    matplotlib labels the minor ticks too (2x10^-2, 3x10^-2, ...), which crowd at print size."""
    k = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    plain_log_ticks(axis, [m * 10.0 ** j for j in k for m in (1, 2, 5) if lo <= m * 10.0 ** j <= hi])


def slope_triangle(ax, x0=0.009, x1=0.018, y0=4e-4, slope=3, text="Debye"):
    y1 = y0 * (x1 / x0) ** slope
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=GREY, lw=0.9)
    ax.text(x1 * 1.06, np.sqrt(y0 * y1), f"{slope:g}", color=GREY, fontsize=FONT, va="center")
    if text:
        ax.text(np.sqrt(x0 * x1), y0 * 0.72, text, color=GREY, fontsize=FONT - 1, ha="center", va="top")


def linestyle(ls):
    return LINESTYLES.get(ls, ls)


def plain(label):
    """Label without LaTeX markup, for printed tables."""
    return re.sub(r"[$\\{}]", "", label).replace("mathsf", "").replace("infty", "inf").replace("rm ", "")


def model_of(path):
    m = re.search(r"_(m2|minf|poly)\.npz$", os.path.basename(path))
    return m.group(1) if m else None


# ------------------------------------------------------------------ IS ensembles
# Paper notation (arXiv:2609.12665, Sec. on the DOS):
#   F(w)   = N[w_a < w] / N                     all non-zero modes
#   F_>(w) : modes with PR_a > (1 + eps)/N, i.e. PR*N - 1 > eps   ("genuine" non-phononic)
#   F_<(w) : modes with PR_a < (1 + eps)/N                          (ultralocal, rattler-like)
#   all three divided by the number of non-zero modes, as the preprint's figures (Felix, 13 Oct), so F = F_< + F_>;
#   norm="set" divides F_> and F_< by their own set sizes (the preprint's Eq. (8) as printed), F = f_< F_< + (1 - f_<) F_>.
#   The paper cuts at eps = 1 (Felix, 16 Oct); near-floor checks with eps_value('2floor', N) (2.7e-3 at N = 1500) or
#   'floor+<d>'; the preprint cut a fixed 2e-3. The methods below take a number (default 1).
#   Frequencies in units of omega_D (default) or, with reduced=False, in LJ units.
SETS = {"all": "all", "F": "all", "gt": "gt", ">": "gt", "F>": "gt", "Fgt": "gt",
        "lt": "lt", "<": "lt", "F<": "lt", "Flt": "lt",
        "filtered": "gt", "removed": "lt"}          # older names
NORM = "all"                                      # default normalisation of cumulative(): "all" or "set"
SYMBOL = {"all": r"\mathcal{F}", "gt": r"\mathcal{F}_{>}", "lt": r"\mathcal{F}_{<}"}


def pr_floor(N):
    """Smallest possible PR*N - 1 of a mode orthogonal to the translations (momentum conservation): one particle
    moving, the other N - 1 compensating uniformly. Exact: (2N - 3)/(N^2 - 3N + 3) = 2/N + 3/N^2 + 3/N^3 + ..."""
    N = np.asarray(N, float)
    return (2 * N - 3) / (N ** 2 - 3 * N + 3)


def eps_value(spec, N):
    """PR*N - 1 threshold for an ensemble of N particles. spec is a number (1, 2e-3), '<c>floor' = c x pr_floor(N),
    the same multiple of the floor at every N (2floor = 2.7e-3 at N = 1500, 3.3e-4 at N = 12000), or 'floor+<d>' =
    pr_floor(N) + d. A mode on one particle with weight w anywhere else has PR*N - 1 ~ pr_floor(N) + 2w, so floor+<d>
    allows the same w <= d/2 at every N, while <c>floor allows w <= (c - 1)/N; floor+1.3347e-3 = 2floor at N = 1500,
    1.5e-3 at N = 12000. A fixed 2e-3 is 1.5x the floor at N = 1500 but 12x at N = 12000."""
    s = str(spec).replace(" ", "")
    if "floor" in s:
        c, _, d = s.partition("floor")
        return float(c or 1) * float(pr_floor(N)) + float(d or 0)
    return float(s)


def mle_powerlaw(w, a, b, min_modes=5):
    """Maximum-likelihood exponent beta of a density ~ w^beta truncated to [a, b]
    (p(w) = (beta+1) w^beta / (b^(beta+1) - a^(beta+1))). Returns beta, number of samples."""
    from scipy.optimize import minimize_scalar
    w = w[(w > a) & (w < b)]
    n = len(w)
    if n < min_modes:
        return np.nan, n
    sl = np.log(w).sum()
    nll = lambda be: -(n * np.log(be + 1) + be * sl - n * np.log(b ** (be + 1) - a ** (be + 1)))
    return minimize_scalar(nll, bounds=(-0.9, 20), method="bounded").x, n


PER_IS = ("R", "X", "W", "PR", "W1", "NZ", "files", "parent", "NNEG", "LMIN")


class _Minima:
    """npz contents with the per-IS arrays restricted to a subset (minima only by default)."""
    def __init__(self, d, keep, n_saddles, known):
        self._d = {k: d[k] for k in d.files}
        n_all = len(d["R"])
        for k in PER_IS:
            if k in self._d and len(self._d[k]) == n_all:
                v = self._d[k]
                self._d[k] = v[keep] if isinstance(v, np.ndarray) else [v[i] for i in np.nonzero(keep)[0]]
        self.files = list(self._d)
        self.n_saddles, self.saddles_known = n_saddles, known

    def __getitem__(self, k):
        return self._d[k]


def saddle_flags(path, d=None):
    """Number of negative eigenvalues per IS (0 = minimum), or None if unknown.
    From the NNEG array written by is_summary.py, else from the sidecar <npz>_saddles.npz written by
    analysis/saddles.py for older summaries (matched by file name)."""
    d = d if d is not None else np.load(path, allow_pickle=True)
    if "NNEG" in d.files and len(d["NNEG"]) == len(d["R"]):
        return np.asarray(d["NNEG"], int)
    side = path[:-4] + "_saddles.npz" if path.endswith(".npz") else path + "_saddles.npz"
    if os.path.exists(side) and "files" in d.files:
        s = np.load(side, allow_pickle=True)
        m = {os.path.basename(str(f)): int(n) for f, n in zip(s["files"], s["NNEG"])}
        return np.array([m.get(os.path.basename(str(f)), 0) for f in d["files"]], int)
    return None


def boot_mean(rows, parent, nboot=200, seed=0, weights=None):
    """Mean over minima of per-minimum rows (minima x points) and its 16-84 % band from resampling parents (all minima
    of a drawn parent included). weights (per minimum): a weighted mean, sum(w rows) / sum(w)."""
    rows = np.asarray(rows, float)
    w = np.ones(len(rows)) if weights is None else np.asarray(weights, float)
    _, inv = np.unique(np.asarray(parent), return_inverse=True)
    S = np.zeros((inv.max() + 1,) + rows.shape[1:]); np.add.at(S, inv, w.reshape((-1,) + (1,) * (rows.ndim - 1)) * rows)
    Wp = np.bincount(inv, weights=w)
    m = S.sum(0) / Wp.sum()
    if nboot <= 0 or len(Wp) < 4:
        return m, m, m
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(nboot):
        c = np.bincount(rng.integers(len(Wp), size=len(Wp)), minlength=len(Wp)).astype(float)
        B.append(np.tensordot(c, S, 1) / (c @ Wp))
    lo, hi = np.percentile(np.array(B), [16, 84], axis=0)
    return m, lo, hi


def load_minima(path, saddles="exclude"):
    """Load a summary npz; with saddles="exclude" (default) IS with negative eigenvalues are dropped."""
    d = np.load(path, allow_pickle=True)
    nneg = saddle_flags(path, d)
    n_all = len(d["R"])
    if nneg is None:
        return _Minima(d, np.ones(n_all, bool), 0, False)
    keep = (nneg == 0) if saddles == "exclude" else np.ones(n_all, bool)
    return _Minima(d, keep, int((nneg > 0).sum()), True)


class Ensemble:
    """One is_summary.py npz: moduli, Debye scale and the per-IS mode lists.
    reduced=True (default): omega/omega_D; reduced=False: LJ units (paper's original axes)."""

    def __init__(self, path, rho=None, model=None, label=None, ls="-", color=None, reduced=True,
                 saddles="exclude"):
        d = load_minima(path, saddles)
        self.n_saddles, self.saddles_known = d.n_saddles, d.saddles_known
        self.path = path
        self.N = int(d["N"])
        self.keys = [str(k) for k in d["keys"]]
        self.R = d["R"].astype(float)
        self.n = len(self.R)
        if "rho" in d.files:
            self.rho = float(d["rho"])
        elif rho is not None:
            self.rho = float(rho)
        else:
            raise ValueError(f"{path}: no rho stored (older is_summary output); pass rho=")
        self.model = model or (str(d["model"]) if "model" in d.files else model_of(path))
        self.label = label or LABELS.get(self.model, self.model or os.path.basename(path))
        self.color = color or COLORS.get(self.model, INK)
        self.ls = linestyle(ls)
        self.K, self.G = self.col("K").mean(), self.col("G").mean()
        self.L = (self.N / self.rho) ** (1 / 3)
        self.cT = np.sqrt(self.G / self.rho)
        self.cL = np.sqrt((self.K + 4 * self.G / 3) / self.rho)
        self.cD = (3 / (1 / self.cL ** 3 + 2 / self.cT ** 3)) ** (1 / 3)
        self.wD = (6 * np.pi ** 2 * self.rho) ** (1 / 3) * self.cD
        self.omega0 = 2 * np.pi * self.cT / self.L                  # first transverse phonon
        self.reduced = reduced
        self.unit = self.wD if reduced else 1.0
        self.w0 = self.omega0 / self.unit                           # in axis units
        self.W = [w.astype(float) / self.unit for w in d["W"]]      # frequencies per IS, axis units
        self.Y = [p.astype(float) * self.N - 1 for p in d["PR"]]    # PR*N - 1 per IS
        self.W1 = [w.astype(float) for w in d["W1"]]
        # number of non-zero modes per IS (3N minus the zero eigenspace): with a partial spectrum
        # (is_summary --modes partial) only the lowest modes are stored, so counts come from here
        nz = np.asarray(d["NZ"], float) if "NZ" in d.files and len(d["NZ"]) == self.n else np.full(self.n, 3.0)
        self.nmodes = 3 * self.N - nz
        self.partial = bool(np.any([len(w) < m for w, m in zip(self.W, self.nmodes)]))
        self.wcap = min(w.max() for w in self.W) if self.partial else np.inf   # F valid below this
        # parent (equilibrium configuration) of each IS: bootstrap resamples parents, so several
        # quenches of one parent (correlated minima) count once. From an explicit "parent" array,
        # else from the file names with a trailing _q<k> / _r<k> replica tag removed.
        if "parent" in d.files:
            par = [str(p) for p in d["parent"]]
        elif "files" in d.files and len(d["files"]) == self.n:
            par = [parent_label(f) for f in d["files"]]
        else:
            par = [str(i) for i in range(self.n)]
        _, self.parent = np.unique(par, return_inverse=True)
        self.groups = [np.nonzero(self.parent == g)[0] for g in range(self.parent.max() + 1)]

    def resample(self, rng):
        """One bootstrap resample: parents drawn with replacement, all their IS included."""
        g = rng.integers(len(self.groups), size=len(self.groups))
        return np.concatenate([self.groups[k] for k in g])

    def boots(self, nboot, seed=0):
        rng = np.random.default_rng(seed)
        return [self.resample(rng) for _ in range(nboot)]

    def col(self, key):
        return self.R[:, self.keys.index(key)]

    def _mask(self, i, eps, which):
        y = self.Y[i]
        return {"all": np.ones_like(y, bool), "gt": y > eps, "lt": y <= eps}[SETS[which]]

    def f_lt(self, eps):
        """Fraction of modes in F_< (the paper's f_<)."""
        return self.n_lt(eps) / self.nmodes.sum()

    def n_lt(self, eps):
        return int(sum((y <= eps).sum() for y in self.Y))

    def cumulative(self, xg, eps=1.0, which="gt", nboot=200, seed=0, norm=None):
        """F, F_> or F_< on the grid xg (axis units). norm="all" (NORM, the preprint's figures) divides each by the
        number of non-zero modes, N_all = 3N - n_zero per IS, so F = F_< + F_>; norm="set" divides F_> and F_< by
        their own set sizes, N_< = the stored modes with PR*N - 1 <= eps (quasi-localised modes sit at low
        frequency) and N_> = N_all - N_<. With a partial spectrum the counts come from N_all, not the stored modes.
        Returns F, lo, hi (16-84 % bootstrap over parents)."""
        masks = [self._mask(i, eps, which) for i in range(self.n)]
        C = np.array([np.searchsorted(np.sort(w[m]), xg) for w, m in zip(self.W, masks)], float)
        cnt = self.denominator(eps, which, norm)
        if cnt.sum() == 0:
            z = np.zeros(len(xg)); return z, z, z
        F = C.sum(0) / cnt.sum()
        if not nboot:
            return F, F, F
        B = np.array([C[k].sum(0) / max(cnt[k].sum(), 1) for k in self.boots(nboot, seed)])
        lo, hi = np.percentile(B, [16, 84], axis=0)
        return F, lo, hi

    def denominator(self, eps, which, norm=None):
        """Per IS, what cumulative() divides the counts by (see there)."""
        return self._counts(eps, "all" if (norm or NORM) == "all" else SETS[which])

    def _counts(self, eps, which):
        nlt = np.array([(y <= eps).sum() for y in self.Y], float)
        return {"all": self.nmodes, "gt": self.nmodes - nlt, "lt": nlt}[which]

    def _modes(self, idx, eps):
        """Pooled F_> at each of its own modes (mode-resolved, for fits)."""
        idx = np.asarray(idx)
        ws = np.sort(np.concatenate([self.W[i][self.Y[i] > eps] for i in idx]))
        return ws, np.arange(1, len(ws) + 1) / self._counts(eps, "gt")[idx].sum()

    def fit(self, x0, x1, eps=1.0, nboot=200, seed=0):
        """Power-law exponent of the mode-resolved F_> in [x0, x1] (axis units) and its
        bootstrap error over IS. The exponent of D(omega) is this minus 1."""
        def slope(idx):
            ws, Fw = self._modes(idx, eps)
            s = (ws > x0) & (ws < x1)
            return np.polyfit(np.log(ws[s]), np.log(Fw[s]), 1)[0] if s.sum() > 2 else np.nan
        a = slope(np.arange(self.n))
        return a, float(np.nanstd([slope(k) for k in self.boots(nboot, seed)]))

    def local_exponent(self, xc, eps=1.0, width=np.sqrt(2), nboot=100, min_modes=20, seed=0):
        """Exponent beta of D(omega) ~ omega^beta in [x/width, x*width] around each centre in xc, by
        maximum likelihood for a power law truncated to that window (the density itself, not the
        history-weighted slope of the cumulative F); NaN where fewer than min_modes modes.
        Returns beta, lo, hi (16-84 % bootstrap over IS)."""
        def curve(idx):
            w = np.concatenate([self.W[i][self.Y[i] > eps] for i in idx])
            return np.array([mle_powerlaw(w, x / width, x * width, min_modes)[0] for x in xc])
        a = curve(np.arange(self.n))
        B = np.array([curve(k) for k in self.boots(nboot, seed)])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(B, [16, 84], axis=0)
        return a, lo, hi

    def beta_mle(self, x0, x1, eps=1.0, nboot=200, seed=0):
        """D(omega) ~ omega^beta in [x0, x1] by maximum likelihood; returns beta, error, n_modes."""
        w = np.concatenate([self.W[i][self.Y[i] > eps] for i in range(self.n)])
        beta, n = mle_powerlaw(w, x0, x1)
        bs = [mle_powerlaw(np.concatenate([self.W[i][self.Y[i] > eps] for i in k]), x0, x1)[0]
              for k in self.boots(nboot, seed)]
        return beta, float(np.nanstd(bs)), n

    def draft_exponent(self, top, eps=1.0, nskip=0, nboot=400, seed=0, idx=None):
        """The draft's procedure: least-squares slope a of log F_> vs log omega at the filtered
        modes below `top` (axis units), dropping the lowest `nskip` points; D ~ omega^beta with
        beta = a - 1. Returns beta, bootstrap error (over parents), number of modes."""
        def slope(k):
            ws, Fw = self._modes(np.asarray(k), eps)
            s = ws < top
            s[:nskip] = False
            return (np.polyfit(np.log(ws[s]), np.log(Fw[s]), 1)[0], int(s.sum())) if s.sum() >= 5 \
                else (np.nan, int(s.sum()))
        a, n = slope(np.arange(self.n) if idx is None else idx)
        err = float(np.nanstd([slope(k)[0] for k in self.boots(nboot, seed)])) if nboot else np.nan
        return a - 1, err, n

    def exponent_scan(self, fracs=(1, 0.8, 0.7, 0.6, 0.5, 0.4), eps=1.0, nskip=1, nboot=400):
        """draft_exponent with the upper end at f * omega_0 for each f: list of dicts."""
        out = []
        for f in fracs:
            b, db, n = self.draft_exponent(f * self.w0, eps, nskip, nboot)
            out.append(dict(frac=f, top=f * self.w0, beta=b, err=db, modes=n))
        return out

    def info(self):
        return dict(file=os.path.basename(self.path), model=self.model, N=self.N, rho=self.rho,
                    n_IS=self.n, n_saddles_excluded=self.n_saddles if self.saddles_known else "unknown", K=self.K, G=self.G, G_K=self.G / self.K, c_T=self.cT, c_L=self.cL,
                    omega_D=self.wD, omega_0=self.omega0, omega_0_over_omega_D=self.omega0 / self.wD)


def xlabel(reduced):
    return r"$\omega/\omega_D$" if reduced else r"$\omega$"


def plot_F(ax, e, xg, eps=1.0, which="gt", band=True, min_count=3, norm=None, **kw):
    F, lo, hi = e.cumulative(xg, eps, which, nboot=200 if band else 0, norm=norm)
    ok = (F * e.denominator(eps, which, norm).sum() >= min_count - 1e-9) & (xg <= e.wcap)   # from the min_count-th mode
    line, = ax.loglog(xg[ok], F[ok], color=kw.pop("color", e.color), ls=kw.pop("ls", e.ls),
                      lw=kw.pop("lw", 1.4), **kw)
    if band:
        ax.fill_between(xg[ok], band_floor(F, lo)[ok], hi[ok], color=line.get_color(), alpha=0.15, lw=0)
    return F


def band_floor(F, lo):
    """Lower edge of a bootstrap band on a log axis. Where the 16 % bound is 0 (more than 16 % of the parent
    resamples have no mode below omega: the modes so far come from one or two parents) the band runs down past the
    axis instead of stopping (it used to end in a vertical edge there, e.g. T_p = 0.06 in Fig. 11)."""
    return np.where(lo > 0, lo, F * 1e-4)


def plot_F_scaled(ax, e, xg, power=4, eps=1.0, xmin=None, xmax=None, band=True, norm=None, **kw):
    """F_>(omega)/omega^power (the paper's Fig. 7), from the 3rd filtered mode, between xmin and xmax (e.g. the
    ensemble's highest filtered mode: above it F_> is flat and the curve would only show the omega^-power)."""
    F, lo, hi = e.cumulative(xg, eps, "gt", nboot=200 if band else 0, norm=norm)
    ok = ((F * e.denominator(eps, "gt", norm).sum() >= 3 - 1e-9) & (xg > (xmin or 0))
          & (xg <= min(e.wcap, np.inf if xmax is None else xmax)))
    ax.loglog(xg[ok], F[ok] / xg[ok] ** power, color=e.color, ls=e.ls, lw=1.4, **kw)
    if band:
        ax.fill_between(xg[ok], band_floor(F, lo)[ok] / xg[ok] ** power, hi[ok] / xg[ok] ** power,
                        color=e.color, alpha=0.15, lw=0)


def plot_fit(ax, e, x0, x1, eps=1.0):
    """Fitted power law on F_>, drawn on the data; returns (exponent, error)."""
    a, da = e.fit(x0, x1, eps)
    ws, Fw = e._modes(np.arange(e.n), eps)
    s = (ws > x0) & (ws < x1)
    c = np.polyfit(np.log(ws[s]), np.log(Fw[s]), 1)
    xx = np.array([ws[s].min(), ws[s].max()])                     # only where there are modes
    ax.loglog(xx, np.exp(np.polyval(c, np.log(xx))), color=INK, lw=1.1, ls=(0, (1.5, 1.5)))
    return a, da


def mark_w0(axes, ens, color=None):
    """Vertical dotted line at omega_0 (axis units): one grey line if all ensembles agree within
    1 %, otherwise one line per ensemble in its colour."""
    w = np.array([e.w0 for e in ens])
    same = np.ptp(w) < 0.01 * w.mean()
    for e in ens[:1] if same else ens:
        for ax in np.atleast_1d(axes):
            ax.axvline(e.w0, color=color or (GREY if same else e.color), lw=0.9, ls=(0, (1, 2)))


# ------------------------------------------------------------------ dynamics
# ------------------------------------------------------------------ tau_alpha(T) fits
def _curve_fit(f, x, y, p0, sigma=None, bounds=(-np.inf, np.inf)):
    from scipy.optimize import curve_fit
    p, C = curve_fit(f, x, y, p0=p0, sigma=sigma, absolute_sigma=sigma is not None, bounds=bounds, maxfev=20000)
    return p, np.sqrt(np.diag(C))


def _safe_exp(x):
    with np.errstate(over="ignore"):
        return np.exp(x)


def fit_vft(T, tau, err=None):
    """VFT, ln tau = ln tau0 + D T0 / (T - T0). Fitted on ln tau (weights 1/(err/tau) if given).
    Returns dict(tau0, D, T0, errors, model=callable T -> tau)."""
    T, lt = np.asarray(T, float), np.log(np.asarray(tau, float))
    sig = None if err is None or not np.all(np.isfinite(err)) else np.asarray(err) / np.asarray(tau)
    f = lambda T, a, D, T0: a + D * T0 / (T - T0)
    p, e = _curve_fit(f, T, lt, [lt.min(), 5.0, 0.5 * T.min()], sig,
                      bounds=([-20, 0.01, 0.0], [20, 200, 0.999 * T.min()]))
    return dict(kind="VFT", tau0=np.exp(p[0]), D=p[1], T0=p[2], err=dict(D=e[1], T0=e[2]),
                model=lambda T: _safe_exp(f(np.asarray(T, float), *p)),
                label=rf"VFT $T_0 = {p[2]:.3f}$")


def fit_parabolic(T, tau, err=None):
    """Parabolic law (Elmatad, Chandler & Garrahan 2009): ln(tau/tau_o) = J^2 (1/T - 1/T_o)^2 below the
    onset T_o, tau ~ tau_o above it. Returns dict(tau_o, J, T_o, errors, model)."""
    T, lt = np.asarray(T, float), np.log(np.asarray(tau, float))
    sig = None if err is None or not np.all(np.isfinite(err)) else np.asarray(err) / np.asarray(tau)
    f = lambda T, a, J, To: a + J ** 2 * np.clip(1 / T - 1 / To, 0, None) ** 2
    p, e = _curve_fit(f, T, lt, [lt.min(), 0.3, T.max()], sig,
                      bounds=([-20, 1e-3, T.min() * 1.01], [20, 10, 5 * T.max()]))
    at_bound = p[2] > 0.99 * 5 * T.max()                    # no onset in the data: T_o unconstrained
    return dict(kind="parabolic" + (" (T_o at bound: onset not in the data)" if at_bound else ""),
                tau_o=np.exp(p[0]), J=p[1], T_o=p[2], err=dict(J=e[1], T_o=e[2]),
                model=lambda T: _safe_exp(f(np.asarray(T, float), *p)),
                label=rf"parabolic $T_o = {p[2]:.3f}$")


def T_at_tau(fit, tau_target, Tmin=0.01, Tmax=5.0):
    """Temperature where a fitted curve reaches tau_target (bisection in 1/T), or nan."""
    Tmin = max(Tmin, 1.0001 * fit.get("T0", 0.0))          # VFT diverges at T0
    lo, hi = 1 / Tmax, 1 / Tmin
    g = lambda x: np.log(fit["model"](1 / x)) - np.log(tau_target)
    try:
        if g(lo) * g(hi) > 0:
            return np.nan
    except (FloatingPointError, ValueError):
        return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        v = g(mid)
        if not np.isfinite(v) or v > 0:
            hi = mid
        else:
            lo = mid
    return 1 / (0.5 * (lo + hi))


def kww_beta(t, F, tau, tmin=0.1, fmin=0.02):
    """Stretching exponent of the alpha decay: least-squares fit of F = A exp(-(t/tau_K)^beta) to the points with
    t >= tmin * tau_alpha and F > fmin (past the cage plateau onset). Returns (beta, A); nan if the fit fails."""
    from scipy.optimize import curve_fit
    t, F = np.asarray(t, float), np.asarray(F, float)
    s = (t >= tmin * tau) & (F > fmin)
    if s.sum() < 5:
        return np.nan, np.nan
    f = lambda x, A, lk, b: A * np.exp(-np.exp(b * (x - lk)))       # x = ln t
    try:
        p, _ = curve_fit(f, np.log(t[s]), F[s], p0=[F[s].max(), np.log(tau), 0.7],
                         bounds=([0, -20, 0.1], [1.5, 20, 2.0]), maxfev=20000)
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return float(p[2]), float(p[0])


def tau_reduced(tau, T, rho):
    return np.asarray(tau) * rho ** (1 / 3) * np.sqrt(T)


def _tau_alpha(t, f, level=np.exp(-1)):
    try:
        from dynamics.analysis import tau_alpha
    except ImportError:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from dynamics.analysis import tau_alpha
    return tau_alpha(t, f, level)


def load_state(model, rho, T, source, kind="swap"):
    """One state point. `source` is either
      - a glob of <prefix>.fs.av files (python -m dynamics fs output), one per sample:
        F = mean over samples, tau from the mean curve, error = standard error over samples
        (or half the first/second-half difference for a single sample); or
      - an .npy dict {"<model>_<T:.2f>": {t, F, tau, halves}} (the older rho = 1.2 scan)."""
    if source.endswith(".npy"):
        d = np.load(source, allow_pickle=True).item()[f"{model}_{T:.2f}"]
        t, F, tau = np.asarray(d["t"], float), np.asarray(d["F"], float), float(d["tau"])
        h = np.asarray(d.get("halves", [np.nan, np.nan]), float)
        err = 0.5 * abs(h[0] - h[1]) if np.all(np.isfinite(h)) else np.nan
        nsamp = 1
    else:
        files = sorted(glob.glob(source))
        if not files:
            raise FileNotFoundError(source)
        A = [np.loadtxt(f) for f in files]
        nsamp = len(files)
        # samples may have different time grids (the scan sample used a guessed tau): tau_alpha per
        # sample on its own grid; the mean F on a common log grid where all samples have data
        taus = np.array([_tau_alpha(a[:, 0], a[:, 1]) for a in A])
        if all(len(a) == len(A[0]) and np.allclose(a[:, 0], A[0][:, 0]) for a in A):
            t = A[0][:, 0]
            F = np.mean([a[:, 1] for a in A], 0)
        else:
            lo = max(a[a[:, 0] > 0, 0].min() for a in A); hi = min(a[:, 0].max() for a in A)
            t = np.logspace(np.log10(lo), np.log10(hi), 120)
            F = np.mean([np.interp(np.log(t), np.log(a[a[:, 0] > 0, 0]), a[a[:, 0] > 0, 1]) for a in A], 0)
        tau = float(np.nanmean(taus)) if nsamp > 1 else _tau_alpha(t, F)
        if nsamp > 1:
            err = np.nanstd(taus, ddof=1) / np.sqrt(np.isfinite(taus).sum())
        else:
            p = files[0][:-len(".fs.av")]
            tb = _tau_alpha(*np.loadtxt(p + ".fs.beg").T)
            te = _tau_alpha(*np.loadtxt(p + ".fs.end").T)
            err = 0.5 * abs(tb - te)
    ok = t > 0
    return dict(model=model, rho=float(rho), T=float(T), kind=kind, t=t[ok], F=F[ok], tau=tau,
                err=err, nsamp=nsamp, reliable=bool(np.isfinite(tau) and t.max() > 5 * tau))


def states_from_tree(root):
    """States from the make_dyn.sh layout <root>/rho<RHO>/<kind>/<model>/T<T>/s<k>/s.fs.av:
    one state per (rho, kind, model, T), samples = the finished s<k> folders."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "rho*", "*", "*", "T*"))):
        parts = d.split(os.sep)
        rho, kind, model, T = float(parts[-4][3:]), parts[-3], parts[-2], float(parts[-1][1:])
        if glob.glob(os.path.join(d, "s*", "s.fs.av")):
            out.append(load_state(model, rho, T, os.path.join(d, "s*", "s.fs.av"), kind))
    return out


def read_states(table):
    """Whitespace table, '#' comments: model rho T kind source; or a make_dyn.sh run folder."""
    if os.path.isdir(table):
        return states_from_tree(table)
    out = []
    for line in open(table):
        s = line.split("#")[0].split()
        if s:
            m, rho, T, kind, src = s[:5]
            if not os.path.isabs(src) and not os.path.exists(src):
                src = os.path.join(os.path.dirname(os.path.abspath(table)), src)
            out.append(load_state(m, float(rho), float(T), src, kind))
    return out


def equal_tau_ratio(states, rho, kind="swap"):
    """T_inf/T_2 at equal tau_alpha at density rho: for each m = 2 state, the m = inf
    temperature with the same tau (log-linear interpolation, no extrapolation).
    Returns tau_2, ratio, and whether both bracketing m = inf states are reliable."""
    pick = lambda m: sorted([s for s in states if s["model"] == m and np.isclose(s["rho"], rho)
                             and s["kind"] == kind and np.isfinite(s["tau"])], key=lambda s: s["tau"])
    s2, si = pick("m2"), pick("minf")
    if len(si) < 2:
        return np.array([]), np.array([]), np.array([], bool)
    lt = np.log([s["tau"] for s in si]); Ti = np.array([s["T"] for s in si])
    tau, rat, rel = [], [], []
    for s in s2:
        x = np.log(s["tau"])
        if lt[0] <= x <= lt[-1]:
            k = min(np.searchsorted(lt, x), len(lt) - 1)
            tau.append(s["tau"]); rat.append(np.interp(x, lt, Ti) / s["T"])
            rel.append(si[k]["reliable"] and si[max(k - 1, 0)]["reliable"] and s["reliable"])
    return np.array(tau), np.array(rat), np.array(rel, bool)


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Debye scale and moduli of is_summary ensembles")
    ap.add_argument("cmd", choices=["info"])
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--rho", type=float, default=None, help="for npz files without a stored rho")
    a = ap.parse_args()
    for f in a.npz:
        i = Ensemble(f, rho=a.rho).info()
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in i.items()))
