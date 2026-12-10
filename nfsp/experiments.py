import csv
import multiprocessing
import os
from dataclasses import replace

from nfsp.config import NFSPConfig

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

torch.set_num_threads(1)
from nfsp.train import train

FIGURE_NUMBERS = [3, 4, 5]
NUM_HANDS = 100000000      # ~1.9M iterations (~52 hands per iteration)
SEED = 42
EVAL_EVERY = 10000
OUTPUT_DIR = "runs/leduc"
PROCESSES = max(1, (os.cpu_count() or 2) - 1)
PLOT_ONLY = False

BASE = NFSPConfig()
RUNS = {
    "nfsp_h128": replace(BASE, hidden_sizes=(128,)),
    "nfsp_h64": replace(BASE, hidden_sizes=(64,)),
    "nfsp_h32": replace(BASE, hidden_sizes=(32,)),
    "nfsp_h16": replace(BASE, hidden_sizes=(16,)),
    "nfsp_h8": replace(BASE, hidden_sizes=(8,)),
    "nfsp_sl_sliding_window": replace(BASE, sl_sliding_window=True),
    "nfsp_sl_exponential": replace(BASE, sl_min_replacement_probability=0.25),
    "nfsp_eta_0.5": replace(BASE, eta=0.5),
    "dqn": replace(BASE, eta=1.0, epsilon_start=0.12, rl_memory_size=2000000),
}
FIGURES = {
    3: [("128 hidden neurons", "nfsp_h128", "average_exploitability"),
        ("64 hidden neurons", "nfsp_h64", "average_exploitability"),
        ("32 hidden neurons", "nfsp_h32", "average_exploitability"),
        ("16 hidden neurons", "nfsp_h16", "average_exploitability"),
        ("8 hidden neurons", "nfsp_h8", "average_exploitability")],
    4: [("NFSP", "nfsp_h128", "average_exploitability"),
        ("NFSP with sliding window SL memory", "nfsp_sl_sliding_window", "average_exploitability"),
        ("NFSP with exponentially-averaging SL reservoir", "nfsp_sl_exponential", "average_exploitability"),
        ("NFSP with anticipatory parameter of 0.5", "nfsp_eta_0.5", "average_exploitability")],
    5: [("NFSP", "nfsp_h128", "average_exploitability"),
        ("DQN, average strategy", "dqn", "average_exploitability"),
        ("DQN, greedy strategy", "dqn", "greedy_q_exploitability")],
}
COLORS = ["blue", "orange", "green", "gold", "hotpink"]


def run_path(output_dir, run, seed):
    return os.path.join(output_dir, f"{run}_seed{seed}.csv")


def run_experiment(job):
    run, hands, seed, eval_every, path = job
    _, rows = train(RUNS[run], hands, seed, eval_every, output=path, verbose=False)
    print(f"[{run}] final exploitability {rows[-1]['average_exploitability']:.4f}", flush=True)


def read_curve(path, column):
    with open(path) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return [int(r["iteration"]) for r in rows], [float(r[column]) for r in rows]


def plot_figure(figure, output_dir, seed):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    last = 1000
    for color, (label, run, column) in zip(COLORS, FIGURES[figure]):
        path = run_path(output_dir, run, seed)
        if os.path.exists(path):
            x, y = read_curve(path, column)
            ax.plot(x, y, color=color, linewidth=1, label=label)
            last = max(last, x[-1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1000, last)
    ax.set_ylim(0.01, 10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Exploitability")
    ax.grid(True, which="major", color="lightgray", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    path = os.path.join(output_dir, f"figure{figure}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    runs = sorted({run for figure in FIGURE_NUMBERS for _, run, _ in FIGURES[figure]})
    if not PLOT_ONLY:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        jobs = [(run, NUM_HANDS, SEED, EVAL_EVERY, run_path(OUTPUT_DIR, run, SEED)) for run in runs]
        with multiprocessing.get_context("spawn").Pool(PROCESSES) as pool:
            list(pool.imap_unordered(run_experiment, jobs))
    for figure in FIGURE_NUMBERS:
        plot_figure(figure, OUTPUT_DIR, SEED)
