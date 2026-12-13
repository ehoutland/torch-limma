__version__ = "0.0.1"

from .dupcor import duplicate_correlation
from .phylo import ar1_reml, phylo_eb, phylo_eb_pvalues, phylo_eb_shrink, phylo_reml, phylode_consensus, split_replicates
from .contrasts import contrasts_fit
from .ebayes import ebayes
from .lmfit import MArrayLM, lm_fit
from .lowess import loess_fit, lowess, weighted_lowess
from .squeeze import fit_f_dist, fit_f_dist_robustly, fit_f_dist_unequal_df1, squeeze_var
from .toptable import top_table
from .voom import EList, voom
