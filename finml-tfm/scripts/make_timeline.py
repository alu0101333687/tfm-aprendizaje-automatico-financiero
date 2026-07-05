from pathlib import Path
import matplotlib.pyplot as plt

out_dir = Path("results/benchmarks")
out_dir.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 3))

events = [
    (2008, "Crisis financiera\n2008"),
    (2011, "Crisis de deuda\nsoberana europea"),
    (2020, "COVID-19"),
    (2022, "Inflación y\nsubida de tipos"),
]

# Línea temporal principal
ax.hlines(
    y=1,
    xmin=2005,
    xmax=2024,
    linewidth=2,
)

# Eventos
for year, label in events:
    ax.plot(
        year,
        1,
        marker="o",
        markersize=10,
    )

    ax.text(
        year,
        1.03,
        label,
        ha="center",
        va="bottom",
        fontsize=10,
    )

# Formato de ejes
ax.set_xlim(2005, 2024)
ax.set_ylim(0.95, 1.10)

ax.set_yticks([])

ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.set_title(
    "Principales crisis y episodios macroeconómicos (2005–2024)",
    fontsize=14,
)

plt.tight_layout()

plt.savefig(
    out_dir / "fig_8_3_crisis_timeline.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()