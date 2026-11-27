"""Parent (equilibrium configuration) of an inherent-structure dump, for bootstraps over parents. No matplotlib, so
the cluster drivers can use it (figlib re-exports it)."""
import os
import re


def parent_label(f):
    """One quench per parent (<set>/t<k>/IS_traj1_snapNNN.dump): the file name repeats across trajectories, so the
    trajectory directory is part of the parent; replica and chain directories (q/r<k>/IS_t<k>_traj1_snapNNN.dump,
    qc_cg/r<k>/...) already carry it in the name and are dropped, as is a trailing _q<k> / _r<k> replica tag."""
    f = str(f); b = re.sub(r"_(q|r)\d+(\.dump)?$", "", os.path.basename(f).replace(".dump", ""))
    t = os.path.basename(os.path.dirname(f))
    return f"{t}/{b}" if re.fullmatch(r"t\d+", t) else b
