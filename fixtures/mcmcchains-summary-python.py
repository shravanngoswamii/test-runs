import arviz_base as azb
import arviz_stats as azs
import numpy as np
import numpyro
from numpyro.diagnostics import print_summary

draws = np.loadtxt("summary-draws.tsv").reshape(4, 256, 2)
posterior = dict(zip(("fare", "travel_time"), draws.transpose(2, 0, 1)))
print(f"ArviZ Stats {azs.__version__}")
data = azb.from_dict({"posterior": posterior})
print(azs.summary(data, ci_prob=0.95, ci_kind="eti", round_to="none"))
print(f"NumPyro {numpyro.__version__}")
print_summary(posterior)
