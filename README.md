# Content Recommendation Engine

**Item-based collaborative filtering over a sparse interaction matrix, serving personalised
catalogue discovery.**

[![CI](https://github.com/jnmht/content-recommendation-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/jnmht/content-recommendation-engine/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#installation)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Paradigm](https://img.shields.io/badge/paradigm-unsupervised-8e44ad)](docs/model-card.md)

---

## The business problem

A catalogue of 1,349 titles and a carousel that shows ten. The engine decides which ten.

The obvious objective — put items the user will engage with at the top — is not the whole
objective, and optimising it alone produces a system that fails at its actual purpose. That
tension is what this repository measures.

## This is the portfolio's unsupervised workstream

There is **no per-example correctness signal**. Nothing in the data says whether recommending
item B to a user who liked item A was right. Two consequences run through every design
decision:

**Evaluation must be extrinsic and planned before training.** The measure is whether a
held-out *future* interaction is recovered. Browsing a list of "similar" titles and finding
them agreeable is not evaluation — it is confirmation bias with a dataframe, and it is what
the original approach to this dataset does.

**Accuracy is not the objective.** A recommender returning the ten most popular items scores
respectably and adds nothing, because the user already knows those titles. Coverage and
novelty are reported *alongside* precision, not after it.

## Results

Gate C, sealed temporal split — trained on interactions to 1998-02-09, evaluated on
interactions from 1998-03-06 onward.

| Arm | P@10 | NDCG@10 | **Catalogue coverage** | **Novelty (bits)** |
|---|---:|---:|---:|---:|
| Most popular | **0.1171** | **0.1463** | 5.1% | 7.92 |
| **Hybrid (α = 0.5)** | 0.1110 | 0.1341 | **11.8%** | 8.42 |
| Item-based CF | 0.0195 | 0.0196 | **36.9%** | **10.86** |
| Random | 0.0073 | 0.0080 | 44.9% | 11.55 |

### Read this table carefully

**Most-popular wins on every accuracy metric, and it is not the answer.**

It surfaces **5.1% of the catalogue** — the same sixty-odd blockbusters to every user, titles
they have already heard of. A discovery product that surfaces no discoveries has failed at
its purpose while passing its metric.

**Item-based CF loses on accuracy by a factor of seven** and covers 36.9% of the catalogue at
nearly three extra bits of novelty. It finds the long tail and ranks it badly.

**The hybrid is the product decision.** It gives up 8% of NDCG against most-popular and
returns **2.3× the catalogue coverage**.

```
NDCG@10  0.15 ┤ ● most popular
              │  ╲
         0.13 ┤   ● hybrid α=0.5
              │    ╲
         0.10 ┤     ╲
              │      ╲
         0.02 ┤       ╲________● item CF
              └──┬────┬────┬────┬────┬───
                 5%  12%  20%  30%  37%   catalogue coverage
```

### The α frontier

`popularity_weight` is the accuracy/discovery dial. It is a **product decision, not a
hyperparameter**: tuning it to maximise NDCG returns the most-popular list, and tuning it to
maximise coverage returns noise.

| α | P@10 | NDCG@10 | Coverage | Novelty |
|---:|---:|---:|---:|---:|
| 0.00 (pure CF) | 0.0270 | 0.0305 | 34.4% | 10.93 |
| 0.20 | 0.0581 | 0.0926 | 18.8% | 8.97 |
| 0.35 | 0.0662 | **0.0980** | 13.7% | 8.62 |
| **0.50 (shipped)** | 0.0703 | 0.0958 | 10.5% | 8.41 |
| 0.65 | 0.0757 | **0.0997** | 8.3% | 8.24 |
| 0.80 | 0.0784 | 0.0980 | 6.5% | 8.12 |
| 1.00 (pure popularity) | 0.0635 | 0.0887 | 5.3% | 7.93 |

*(Validation split.)* Note that NDCG is nearly flat between α = 0.35 and 0.80 while coverage
falls by half. Most of the accuracy is bought by the first fraction of popularity weight; the
rest buys only concentration.

## Three engineering decisions

### 1. Temporal split, never random

A recommender predicts the future from the past. A random split hands the model interactions
that happened *after* the ones it is scored on — target leakage in its purest form.

Cold start is **reported, not filtered**: 18 items and 205 users in the sealed split were
never seen in training. They bound achievable recall, and hiding them would inflate every
number.

### 2. Shrinkage on the similarity matrix

Two obscure items rated by the same three people have a raw cosine similarity near 1.0. That
similarity is noise — and untreated it *dominates* every neighbourhood it appears in, because
nothing legitimate reaches 1.0.

Each pair is shrunk toward zero in proportion to how little co-rating evidence supports it,
with a hard floor at five co-raters. On this corpus that removes 63% of item pairs.

### 3. Mean-centring before similarity

Raw rating vectors conflate *this item is liked* with *this user rates generously*.
Subtracting each user's mean measures agreement about **relative** preference, which is what
similarity is supposed to mean.

## Installation and usage

```bash
git clone https://github.com/jnmht/content-recommendation-engine.git
cd content-recommendation-engine
make setup && make data

make train     # fit and score every arm on the validation split
make frontier  # sweep the alpha accuracy/discovery frontier
make test      # 23 tests
make gate-c    # open the SEALED temporal split
```

## Repository layout

```
├── config/default.yaml            every tunable value, with its reasoning
├── data/raw/                      interactions + catalogue (2 MB, committed)
├── docs/                          architecture · model card · project charter
├── notebooks/                     01_discovery_versus_accuracy.ipynb
├── src/recommendation_engine/
│   ├── data.py                    filtering, temporal splitting, cold-start reporting
│   ├── model.py                   item CF, hybrid, and the baselines it must beat
│   ├── evaluate.py                P@k, NDCG@k, coverage, novelty
│   └── train.py                   fit and compare every arm identically
└── tests/                         23 tests
```

## Operational notes

| Property | Value |
|---|---|
| Serving mode | Batch — nightly similarity refresh, precomputed lists |
| Catalogue | 1,349 items, 943 users, 99,287 interactions |
| Shipped arm | Hybrid, α = 0.5 |
| **Primary guardrail** | Catalogue coverage ≥ 10% — a discovery surface that stops discovering |
| Governance tier | T3 — no consequential decision about a person |

## Documentation

- [Model card](docs/model-card.md)
- [Architecture](docs/architecture.md)
- [Project charter](docs/project-charter.md)
- [Data](data/README.md)
- [Platform engineering handbook](https://github.com/jnmht/ml-platform-engineering-handbook)

## Licence

[MIT](LICENSE).
