# Architecture

How this engine maps onto the
[platform reference architecture](https://github.com/jnmht/ml-platform-engineering-handbook/blob/main/docs/04-reference-architecture.md).

## Plane mapping

| Reference plane | This implementation |
|---|---|
| **Data plane** | Interaction log → iterative density filter → **temporal split** → user-item matrix. |
| **Training plane** | Fit item similarity; score every arm through one evaluation function. |
| **Serving plane** | Batch. Nightly similarity refresh, precomputed top-k per user. |
| **Observability plane** | **Catalogue coverage**, NDCG, novelty, head concentration, cold-item share. |

## Flow

```mermaid
flowchart TB
    L[("Interaction log<br/>100,003 events")]
    F["Iterative density filter<br/><i>≥5 per user and item, to convergence</i>"]
    S["Temporal split<br/><i>train ≤ 1998-02-09 · test ≥ 1998-03-06</i>"]
    M["User-item matrix<br/><i>943 × 1,349, 7.8% dense</i>"]
    C["Mean-centre per user"]
    SIM["Cosine similarity<br/>+ co-rating shrinkage<br/>+ 5-co-rater floor"]
    N["Top-50 neighbourhood per item"]
    L --> F --> S --> M --> C --> SIM --> N

    subgraph SCORE["Scoring"]
        CF["CF affinity"]
        POP["Popularity"]
        RN1["rank-normalise"]
        RN2["rank-normalise"]
        BL["α·pop + (1−α)·cf"]
        CF --> RN1 --> BL
        POP --> RN2 --> BL
    end
    N --> CF
    M --> POP
    BL --> EX["Exclude seen"] --> TOPK["Top-k"]
```

## The unsupervised problem

There is no per-example correctness signal. Nothing says whether recommending B to a user who
liked A was right.

That has a specific practical consequence: **the system cannot be validated on its own terms.**
Inspecting a similarity list and finding the titles agreeable feels like verification and is
not — it is confirmation bias with a dataframe, and it is the entire evaluation in most
tutorial treatments of this problem.

The evaluation here is **extrinsic**: hold out a *future* window, and measure whether the
engine ranks items the user actually engaged with later above the ones they did not. That
design was fixed at Gate A, before any similarity matrix was computed, because the temptation
to define success after seeing the output is strongest in exactly this setting.

## Why rank normalisation

Raw CF affinity is a weighted rating average of roughly 0–5. Raw popularity is a count in the
hundreds.

Blended on their native scales, popularity dominates at every α except approximately zero, and
the α parameter measures nothing. Both vectors are therefore mapped to [0, 1] **by rank**
before blending, which makes α an interpretable dial: α = 0 is pure CF ordering, α = 1 is pure
popularity ordering, and the values in between interpolate the two orderings rather than two
incommensurable magnitudes.

## Why shrinkage matters more than the similarity metric

On a long-tailed catalogue the dominant failure is not choosing cosine over Pearson. It is
that **thinly-supported pairs reach the top of every neighbourhood**.

```
Two items, six ratings each, three users in common, all agreeing.
Raw cosine similarity: ~1.0

Two items, four hundred ratings each, two hundred in common, mostly agreeing.
Raw cosine similarity: ~0.6
```

Untreated, the first pair outranks the second everywhere. Shrinking by
`co_ratings / (co_ratings + λ)` pulls low-evidence pairs toward zero, and a hard floor at five
co-raters removes them entirely. On this corpus that zeroes 63% of item pairs.

## Why coverage is a CI guardrail, not a metric

Popularity bias is a **feedback loop**: recommending popular items generates interactions with
them, which raises their popularity, which raises their recommendation rate. Left alone, a
catalogue collapses to a head of a few dozen titles.

Every accuracy metric *improves* while that happens. An optimisation that concentrates
recommendations looks like a straightforward win in every number a reviewer would normally
check.

The coverage floor is therefore enforced in CI, alongside the tests, rather than watched on a
dashboard. A change that raises NDCG by collapsing coverage fails the build.

## Failure modes and controls

| Failure mode | Control | Where |
|---|---|---|
| Future interactions in training | Temporal split; `mode: random` raises | `data.py` |
| Cold users and items hidden | Counted and logged; never filtered | `data.py` |
| Single-pass density filter leaving sparse rows | Iterative filtering to convergence | `data.py` |
| Similarity from coincidence | Shrinkage plus a co-rating floor | `model.py` |
| Generous raters read as item quality | Per-user mean centring | `model.py` |
| Zero-variance users producing NaN similarity | Degenerate norms guarded; non-finite values zeroed | `model.py` |
| Popularity dominating the blend at every α | Rank normalisation before blending | `model.py` |
| Recommending what the user just watched | `exclude_seen`, on by default | `model.py` |
| Padding a short list with seen items | Returns fewer than k rather than padding | `model.py` |
| Accuracy optimisation collapsing the catalogue | Coverage floor enforced in CI | `evaluate.py`, CI |
| Success defined after seeing the output | Evaluation protocol fixed at Gate A | charter |

## Deliberate deviations

**No feature store.** The only input is the interaction matrix, rebuilt nightly. Expires if
item metadata is introduced — which the model card names as the standard remedy for cold
items, and which brings a genuine point-in-time problem with it.

**No model registry.** The artefact is a similarity matrix regenerated nightly in seconds.

**No matrix factorisation or neural retrieval.** Either would very likely improve ranking on
the tail, which is item CF's binding weakness. Not used here because the catalogue is small
enough that an exact item-item matrix is cheap and fully inspectable, and inspectability is
worth more at this scale than a few points of NDCG. Recorded as the next step rather than an
oversight.
