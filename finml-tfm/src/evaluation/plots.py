from pathlib import Path
import matplotlib.pyplot as plt

def save_equity_curve(pf, out_path: Path, title: str):
    fig = pf.value().plot(title=title)
    fig.figure.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig.figure)
