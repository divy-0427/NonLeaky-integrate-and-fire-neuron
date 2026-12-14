"""Run every experiment and regenerate all figures in figures/."""
import importlib
import time

MODULES = [
    "exp01_traces", "exp02_isi_hist", "exp03_sweep_mu", "exp04_sweep_sigma",
    "exp05_dt_convergence", "exp06_mc_error", "exp07_fano", "exp08_qq",
]

if __name__ == "__main__":
    for name in MODULES:
        t0 = time.time()
        print(f"[{name}]")
        importlib.import_module(name).main()
        print(f"  done in {time.time() - t0:.1f}s")
