# xfp_leduk_poker

Full-width extensive-form fictitious play (XFP) on Leduc Hold'em, implemented from scratch in Python and NumPy. It reproduces Figures 1 and 2 of Heinrich & Silver (2016), [*Deep Reinforcement Learning from Self-Play in Imperfect-Information Games*](https://arxiv.org/abs/1603.01121).

There are two implementations of the same algorithm:

| File | What it is | 1000 iterations |
|---|---|---|
| [`leduc_tree.py`](leduc_tree.py) | Leduc game tree and a readable reference XFP (dictionaries, recursion) | 9.1 s |
| [`xfp_fast.py`](xfp_fast.py) | Vectorised XFP: the tree is flattened into NumPy arrays and every pass runs one depth level at a time. Produces Figures 1 and 2. | 0.55 s |

Both give identical exploitability curves (to within 4.4e-16). With the same stepsize convention, they also match OpenSpiel's `XFPSolver` to within 1.3e-15.

## Results

**Figure 1: constant stepsizes.** Larger constant stepsizes improve faster at first, then level off at higher exploitability. Only stepsize 1/T keeps improving.

![Figure 1](figures/xfp_figure1.png)

**Figure 2: noisy best responses** (stepsize 1/T, a random action with probability ε at each backward-induction step). More noise means a higher final exploitability, but fictitious play degrades gracefully and never diverges.

![Figure 2](figures/xfp_figure2.png)

The raw numbers are in [`figures/xfp_figure1.csv`](figures/xfp_figure1.csv) and [`figures/xfp_figure2.csv`](figures/xfp_figure2.csv).

## Usage

```bash
pip install -r requirements.txt

# Fast XFP: Figures 1 and 2 (about 11 s), saved to runs/xfp_figure1/ and runs/xfp_figure2/
python xfp_fast.py [--figures 1 2] [--iterations 1000] [--seed 0]

# Reference XFP: one curve, saved to runs/xfp_scratch/
python leduc_tree.py [--iterations 1000] [--paper-stepsize]
```

From Python:

```python
from leduc_tree import build_tree
from xfp_fast import FlatTree, run_xfp, exploitability, uniform_policy

tree = FlatTree(build_tree())
print(exploitability(tree, uniform_policy(tree)))   # 2.3736...
curve = run_xfp(tree, 1000, stepsize="1/T")          # or stepsize=0.1, noise=0.2, seed=1
```

## Documentation

[`docs/xfp_documentation.pdf`](docs/xfp_documentation.pdf) (source: [`docs/xfp_documentation.tex`](docs/xfp_documentation.tex)) covers:
- the Leduc rules and tree representation
- best responses, exploitability and the realization-weighted average-strategy update
- both implementations, including why the vectorisation is correct
- validation, timings and results

## Details

- **Game tree.** Cards are represented by rank, which is exact for Leduc because suits never matter. The tree has 1,936 nodes and 288 information sets (144 per player), with exact chance probabilities for the merged deals.
- **Best response.** One action per information set, chosen by backward induction over information sets in order of decreasing depth. Each history in a set is weighted by its chance and opponent reach probability.
- **Average-strategy update.** Equation (1) of the paper: each strategy is weighted by its realization probability, so the result is equivalent to mixing whole strategies.
- **Exploitability.** ½ × [u₀(BR(π¹), π¹) + u₁(π⁰, BR(π⁰))], computed exactly over the full tree.
- **Stepsize.** `xfp_fast.py` uses the paper's 1/T. `leduc_tree.py` defaults to OpenSpiel's 1/(T+1); pass `--paper-stepsize` for 1/T.
- **Ties.** Actions whose values are within 1e-9 count as tied and go to the first action (fold, check/call, bet/raise), so results don't depend on floating-point summation order.
