# BF-RADAR

Code and results for the article *Certified evidence fusion for Byzantine-tolerant containment of volumetric attacks in multi-domain SD-WAN*.

Controllers of different domains share a federated attack detector. They jointly certify an upper bound on its false-positive rate, turn its verdicts into sequential evidence, and act on each other's evidence only when a permissioned ledger has fused it with a rule that ignores the *f* largest reports.

## Quick start

    pip install -r requirements.txt
    python -m pytest -q          # tests, no data needed
    python verify_claims.py      # recomputes every number of the paper from results/
    python figures.py            # redraws the figures into figures/

## Full reproduction

    python get_data.py           # downloads the public datasets and checks their SHA-256
    python experiments.py 2      # 30 replicates with 2 processes, about 55 minutes on two cores; overwrites results/
    python experiments_extra.py 2  # tuned window rule and forged alerts, about 17 minutes
    python experiments.py 2 2    # quick run with two replicates

Every random draw is seeded by the replicate number. Small differences are possible with other NumPy or BLAS versions.

## Contents

| Path | Purpose |
|:--|:--|
| `bfradar/detector.py` | data preparation, neural network, federated training, quorum validation, false-positive certificate |
| `bfradar/evidence.py` | likelihood-ratio increments, thresholds, Low-Sum-CUSUM fusion, benign-traffic simulation |
| `bfradar/ledger.py` | ECDSA signatures, hash chain, message-level PBFT timing |
| `bfradar/network.py` | multi-domain topology, link model, attacks, scrubbing, rerouting, all schemes |
| `experiments.py` | main experiments and parameter sweeps |
| `experiments_extra.py` | sweep of the window rule, forged alerts during flash crowds |
| `results/*.csv` | one row per replicate and configuration |
| `paper_values.py`, `paper_values.json` | every number quoted in the paper, and the code that computes it |
| `verify_claims.py` | compares the two |
| `figures.py`, `stats.py` | figures and statistics |

`network.csv` and `sensitivity.csv` also hold rows with `alarm = window`: an untuned window rule (10 records in 0.5 s). The paper uses the tuned sweep in `window.csv` instead, because the untuned rule hardly ever fires at 1% sampling and would flatter the proposed method.

## What is measured and what is modelled

Measured: training and predictions on held-out records of CICIDS2017 and UNSW-NB15, signatures and their verification.
Modelled: link load, loss and delay (flow level), delays between controllers, PBFT message timing, rule installation time.
Not covered: packet-level dynamics, a deployed blockchain platform, live traffic.

The fusion statistic is the Low-Sum-CUSUM of Fellouris, Bayraktar and Lai, IEEE Transactions on Information Theory 64 (2018) 3346-3360, https://doi.org/10.1109/tit.2017.2755025.

The code was written with the assistance of Claude Opus 5.6 (Anthropic).

## Data sources

- CICIDS2017, Canadian Institute for Cybersecurity, in the sample released with MTH-IDS (Western OC2 Lab).
- UNSW-NB15, UNSW Canberra; the published training and testing partitions.

Please cite the dataset papers when you use the data. This repository does not redistribute them.

## License

MIT, see `LICENSE`.
