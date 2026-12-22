import sys, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, arviz as az
print("arviz", az.__version__)
def t(label, f):
    try: r = "ok  " + str(f()).replace("\n", " ")[:200]
    except Exception as e: r = f"ERR {type(e).__name__}: {str(e)[:200]}"
    print(f"{label:34}{r}")
def run(dt):
    s = dt["sample_stats"]
    t("groups", lambda: list(dt.children))
    t("diverging dtype", lambda: (s.diverging.dtype, s.diverging.sizes, int(s.diverging.isnull().sum())))
    t("summary", lambda: az.summary(dt).shape)
    t("loo", lambda: az.loo(dt).elpd)
    t("bfmi", lambda: az.bfmi(dt))
    t("diagnose", lambda: az.diagnose(dt))
    for name in ("plot_pair", "plot_trace", "plot_trace_dist", "plot_rank_dist", "plot_energy"):
        t(name, lambda: type(getattr(az, name)(dt, **({} if name == "plot_energy" else {"var_names": ["μ", "τ"]}))).__name__)
for f in sys.argv[1:]:
    print("\n#", f)
    dt = az.from_netcdf(f)
    run(dt)
    if dt["sample_stats"].diverging.dtype.kind == "f":
        print("-- the same with the NaN set to False")
        s = dt["sample_stats"].to_dataset()
        s["diverging"] = s.diverging.fillna(0).astype(bool)
        dt["sample_stats"] = type(dt)(s)
        run(dt)
