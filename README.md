# ATLAS: Adaptive Topology-based Learning at Scale for Homophilic and Heterophilic Graphs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595592.svg)](https://doi.org/10.5281/zenodo.25595592)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code for the KDD 2027 paper **"ATLAS: Adaptive Topology-based Learning at Scale for Homophilic and Heterophilic Graphs"** by Turja Kundu and Sanjukta Bhowmick (University of North Texas).

- **Paper:** https://doi.org/10.1145/3862868.3871228
- **Archived code (Zenodo):** https://doi.org/10.5281/zenodo.25595592
- **Source repository:** https://github.com/atlaspaper16/ATLAS

ATLAS turns graph topology into precomputed input features and trains an MLP on them. The features are multi-resolution Louvain communities, one-hop neighbor features (NF), and multi-hop label priors (LPF). Training needs no message passing, and inference does not use the adjacency matrix.

## Repository contents

| File | Purpose |
|---|---|
| `main_community.py` | Main program: preprocessing, training, evaluation, NF, LPF, feature reduction |
| `community_features.py` | Louvain communities and adaptive resolution search (Algorithm 1) |
| `dir_features.py` | Directional NF/LPF for directed graphs |
| `model_community.py` | MLP models |
| `dataset.py`, `data_utils.py` | Dataset loading, splits, and metrics |
| `parse.py` | Command-line options |
| `logger.py` | Result logging |
| `run.sh` | Commands and hyperparameters for each dataset |
| `LICENSE` | MIT License |
| `data/` | Chameleon-Filtered and Squirrel-Filtered, with their splits |

## Requirements

- Linux and an NVIDIA GPU with CUDA 12. RAPIDS (cuDF/cuGraph) is required.
- Python 3.10, PyTorch 2.4.0, PyTorch Geometric 2.6.1, RAPIDS 24.06

The timings in the paper were measured on one NVIDIA A40 (45 GiB) with 2x Xeon Silver 4309Y CPUs and 503 GiB RAM. The small datasets need far less.

## Installation

```bash
git clone https://github.com/atlaspaper16/ATLAS.git
cd ATLAS

# 1) Create the environment
conda create -y -n atlas python=3.10
conda activate atlas

# 2) PyTorch 2.4.0 with CUDA 12.4
conda install -y -c pytorch -c nvidia \
  pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.4

# 3) PyTorch Geometric 2.6.1
pip install torch_geometric==2.6.1
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.4.0+cu124.html

# 4) RAPIDS 24.06 and the remaining packages.
#    RAPIDS 24.06 needs numpy<2 and pandas<2.2.3, so do not upgrade them.
pip install --extra-index-url https://pypi.nvidia.com \
  "rmm-cu12==24.06.*" "cudf-cu12==24.06.*" "pylibcugraph-cu12==24.06.*" \
  "pylibcugraphops-cu12==24.06.*" "cugraph-cu12==24.06.*" \
  "numpy<2" "pandas<2.2.3" "setuptools<81" \
  ogb scipy scikit-learn networkx python-louvain gdown
```

## Quick start

Chameleon-Filtered is included, so this runs without any download:

```bash
python main_community.py --dataset chameleon-filtered --res 'none' \
  --epochs 30 --batch_size 256 --num_layers 1 --dropout 0.5 \
  --min_q 0.7 --del_q 0.1 --runs 10 --metric acc --lr .001
```

## Data

All data goes in the `data/` folder.

**No action needed.** Chameleon-Filtered and Squirrel-Filtered are included. Cora, Actor, Tolokers, Amazon-Ratings, Questions, Roman-Empire, Flickr, Reddit, Yelp, AmazonProducts, ogbn-products, and Penn94 download automatically on first use.

**Manual download.** Arxiv-Year, Genius, Twitch-Gamers, Snap-Patents, and Pokec need the extra files below. They come from the [LINKX benchmark](https://github.com/CUAI/Non-Homophily-Large-Scale) (Lim et al., NeurIPS 2021) and [Stanford SNAP](https://snap.stanford.edu/data/twitch_gamers.html). Run these commands from the repository root (the folder that contains `main_community.py`), not from inside `data/`:

```bash
ls main_community.py   # must succeed; if not, cd to the repository root first
mkdir -p data/splits data/snap-patents data/pokec

# Splits for Arxiv-Year, Genius, and Twitch-Gamers
BASE=https://raw.githubusercontent.com/CUAI/Non-Homophily-Large-Scale/master/data/splits
for d in arxiv-year genius twitch-gamer; do
  curl -fL "$BASE/$d-splits.npy" -o "data/splits/$d-splits.npy"
done

# Twitch-Gamers: features and edges, from Stanford SNAP
curl -fL https://snap.stanford.edu/data/twitch_gamers.zip -o data/twitch_gamers.zip
unzip -o -j data/twitch_gamers.zip -d data/twitch_tmp
mv data/twitch_tmp/*features.csv data/twitch-gamer_feat.csv
mv data/twitch_tmp/*edges.csv data/twitch-gamer_edges.csv
rm -r data/twitch_tmp data/twitch_gamers.zip

# Snap-Patents: graph and splits
gdown 1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia -O data/snap-patents/snap_patents.mat
gdown 12xbBRqd8mtG_XkNLH8dRRNZJvVM4Pw-N -O data/splits/snap-patents-splits.npy

# Pokec: graph and splits
gdown 1575QYJwJlj7AWuOKMlwVmMz8FcslUncu -O data/pokec/pokec.mat
gdown 1ZhpAiyTNc0cE_hhgyiqxnkKREHK7MK-_ -O data/pokec/pokec-splits.npy
```

The folder should then look like this:

```
data/
├── chameleon-filtered.npz          (included)
├── squirrel-filtered.npz           (included)
├── twitch-gamer_feat.csv
├── twitch-gamer_edges.csv
├── snap-patents/
│   └── snap_patents.mat
├── pokec/
│   ├── pokec.mat
│   └── pokec-splits.npy
└── splits/
    ├── arxiv-year-splits.npy
    ├── genius-splits.npy
    ├── twitch-gamer-splits.npy
    └── snap-patents-splits.npy
```

If `gdown` reports "Cannot retrieve the public link of the file", Google Drive is limiting downloads. Try again later, or open `https://drive.google.com/file/d/<ID>/view` in a browser, download the file, and save it under the name shown above.

## Running the experiments

`run.sh` lists the commands and hyperparameters for each dataset. We recommend copying the command for the dataset you need. To run everything in sequence, which takes a long time, use:

```bash
bash run.sh
```

### Dataset names

| Paper | `--dataset` values |
|---|---|
| Table 2 | `cora`, `tolokers`, `chameleon-filtered`, `amazon-ratings`, `questions`, `squirrel-filtered`, `actor`, `roman-empire` |
| Table 3 | `reddit2` (Reddit), `ogbn-products`, `flickr`, `yelp`, `amazon-products` |
| Table 5 | `penn94`, `pokec`, `arxiv-year`, `snap-patents`, `genius`, `twitch-gamer` |

### Model variants

| Variant | Flags to add |
|---|---|
| ATLAS | none |
| ATLAS-NF | `--NF` |
| ATLAS-LPF | `--LPF <hops>` |
| ATLAS-NF-LPF | `--NF --LPF <hops>` |
| ATLAS-NF-LPF-DIR | `--NF --LPF <hops> --dir --NF_norm row` |
| ATLAS-FR | `--CFR <ratio>` for community features, `--NF <ratio>` for neighbor features |

### Main options

| Option | Meaning |
|---|---|
| `--res` | `'none'` runs the adaptive search. A list such as `'0.5 1.0 2.8'` uses those Louvain resolutions. |
| `--min_q` | Minimum modularity, Q_min |
| `--del_q` | Maximum modularity gap, Δ_max |
| `--NF_norm` | `sum` (AX, default) or `row` (D⁻¹AX) |
| `--metric` | `acc`, `f1`, or `rocauc` |
| `--runs`, `--seed` | Number of runs and random seed |

Run `python main_community.py --help` for the full list.

## Output

- `results/<dataset>.csv`: one line per command, with the settings, mean ± standard deviation, and timings. `Final Test` is the test score at the epoch with the best validation score.
- `<dataset>_training_log.txt`: loss and scores for each epoch.
- `comm_res<resolution>.pkl`: the saved Louvain partition.

Louvain and GPU training are not fully deterministic, so small differences from the paper are expected.

## Citation

```bibtex
@inproceedings{kundu2027atlas,
  title     = {{ATLAS}: Adaptive Topology-based Learning at Scale for Homophilic and Heterophilic Graphs},
  author    = {Kundu, Turja and Bhowmick, Sanjukta},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  publisher = {ACM},
  address   = {New York, NY, USA},
  location  = {San Jose, CA, USA},
  doi       = {10.1145/3862868.3871228}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets are not covered by this license. They belong to their original authors and keep their own terms.

## Contact

Turja Kundu, turjakundu@my.unt.edu, or open an issue in this repository.

## Acknowledgement

Supported in part by NSF CCF#2331301. We thank the authors of [LINKX](https://github.com/CUAI/Non-Homophily-Large-Scale), [Platonov et al.](https://github.com/yandex-research/heterophilous-graphs), [SNAP](https://snap.stanford.edu/data/twitch_gamers.html), and [OGB](https://github.com/snap-stanford/ogb) for their data and code.
