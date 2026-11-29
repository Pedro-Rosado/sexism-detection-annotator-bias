"""Small helpers to print and save results consistently."""
import matplotlib

matplotlib.use("Agg")  # figures are written to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src import config


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    """Save a table as CSV in the outputs folder and print it."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.OUTPUT_DIR / f"{name}.csv", index=index)
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=index))


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG in the outputs folder."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.OUTPUT_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
