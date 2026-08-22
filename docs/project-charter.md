# Project Charter — Content Recommendation Engine

**Status:** Approved at Gate A. Gate C passed with the accuracy/discovery trade-off explicitly
accepted; see [model card](model-card.md#the-finding).

## 1. Decision

**What decision changes?** Which ten catalogue items appear in a user's discovery carousel.

**Who acts on the output?** The discovery surface in the client application.

**What happens today?** A hand-curated editorial list, identical for every user.

## 2. Value

| Field | Value |
|---|---|
| Business metric | **Discovery rate** — share of engagements with items the user had not previously interacted with |
| Guardrail | **Catalogue coverage ≥ 10%** |
| Governance tier | **T3** — no consequential decision about a person |

**The business metric is discovery, not engagement.** That distinction is the charter's most
important line. Optimising engagement alone converges on the popularity chart, which
maximises clicks and surfaces nothing new — and does so while every accuracy metric improves.

## 3. Prediction specification

| Field | Value |
|---|---|
| Unit of prediction | One user, one carousel slot |
| Target | Ranked list of catalogue items |
| Paradigm | **Unsupervised** — item-based collaborative filtering |
| **Per-example correctness signal?** | **None** — this is what makes the evaluation design load-bearing |

## 4. Evaluation protocol

**Fixed here, before any similarity matrix was computed.** The temptation to define success
after seeing the output is strongest in an unsupervised setting, where any list of "similar"
items can be made to look convincing.

| Element | Decision |
|---|---|
| Split | **Temporal.** Train on the past, evaluate on the future. Never random. |
| Positive signal | Rating ≥ 4 in the held-out window |
| Accuracy metrics | Precision@10, Recall@10, NDCG@10 |
| **Discovery metrics** | **Catalogue coverage, mean novelty in bits** |
| Baselines | Most-popular **and** random, scored through the identical function |
| Cold start | Reported, never filtered |

**Most-popular is a required baseline, not a courtesy.** Popularity baselines are notoriously
competitive on ranking metrics, and a recommender project that omits one can be
comprehensively wrong about its own value. It was, here: most-popular beat every personalised
arm on accuracy.

## 5. Cost asymmetry

| Error | Consequence | Relative cost |
|---|---|---|
| **Recommending something the user ignores** | One wasted carousel slot | **1** |
| **Never surfacing an item the user would have loved** | An unmade discovery. Invisible — nobody reports the recommendation they never received. | **3** |

The second error is untrackable by construction, which is precisely why coverage is a
guardrail rather than a metric: it is the only observable proxy for a failure nobody can
report.

## 6. Baseline

| Field | Value |
|---|---|
| Trivial baseline | Random selection — NDCG@10 0.0080 |
| **Strong baseline** | **Most popular — NDCG@10 0.1463, coverage 5.1%** |
| Incumbent | Hand-curated editorial list, identical for all users |
| Minimum bar | Beat random decisively; reach ≥ 10% coverage; stay within 15% of most-popular NDCG |

Achieved: NDCG 0.1341 (8% below most-popular), coverage 11.8%.

## 7. Data

| Field | Value |
|---|---|
| Interactions | 99,287 after filtering |
| Users / items | 943 / 1,349 |
| Period | 1997-09 → 1998-04 |
| **Structural property** | Severely long-tailed: median item has 27 interactions, maximum 584 |

## 8. Architecture deviations

1. **No feature store** — interaction matrix rebuilt nightly. Expires if item metadata is
   introduced.
2. **No model registry** — similarity matrix regenerated nightly in seconds.
3. **No matrix factorisation** — the catalogue is small enough that an exact item-item matrix
   is cheap and fully inspectable, which is worth more at this scale than a few points of
   NDCG. Recorded as the next step.

## 9. The α decision

`popularity_weight` is a **product decision reserved to the product owner**, not a
hyperparameter for the modelling team to optimise.

| If tuned to maximise | Result |
|---|---|
| NDCG | α → 1. The popularity chart. |
| Coverage | α → 0. Noise. |

The frontier is published in the model card so the choice is made against evidence. α = 0.5
sits in a region where NDCG is nearly flat and coverage is still double the popularity
baseline.

## 10. Post-deployment evaluation

**Production evaluation:** discovery rate as the charter metric, alongside NDCG and coverage
on one dashboard so divergence is visible.

**Highest-severity monitor:** catalogue coverage. Popularity bias is self-reinforcing, and
every accuracy metric improves while a catalogue collapses.

**Ground truth latency:** one day.

## 11. Constraints on use

- Similarity is **not** a quality signal and must not inform editorial or licensing decisions.
- The interaction matrix is a modelling input, not a customer record.
- A cold user receives the popularity ranking, and it must not be presented as personalised.

## Sign-off

| Role | Status |
|---|---|
| Product owner (catalogue discovery) | Approved; α = 0.5 selected from the published frontier |
| Engineering lead | Approved |
| Risk function | Not required at T3 |
