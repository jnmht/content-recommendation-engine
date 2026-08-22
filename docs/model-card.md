# Model Card — Recommendation Engine

## Identity

| Field | Value |
|---|---|
| Model name | `content_recommendation_engine` |
| Version | 2.2.0 |
| **Shipped arm** | **Hybrid**, α = 0.5 |
| Components | Item-based CF (cosine, mean-centred, shrunk) blended with popularity by rank |
| Paradigm | **Unsupervised** — no per-example correctness signal |
| Governance tier | **T3** — no consequential decision about a person |

## Ownership

| Role | Assignment |
|---|---|
| Owner (individual) | Repository maintainer — see `CODEOWNERS` |
| Product owner | Catalogue discovery |

## Intended use

**Decision supported:** which ten catalogue items appear in a user's discovery carousel.

**Consumers:** the discovery surface in the client application.

## Out-of-scope use

- **Not a quality signal.** A high similarity score means two items are engaged with by
  similar people, not that either is good. Using these scores to rank items by merit, promote
  them editorially, or negotiate licensing reads a co-engagement statistic as a judgement.
- **Not for user profiling.** The interaction matrix is a modelling input, not a customer
  record. It must not be used to infer attributes about a person.
- **Not for cold users.** A user with no interactions receives the popularity ranking. That
  is a fallback, not a personalised recommendation, and it must not be presented as one.
- **Not valid across catalogue redesigns.** Similarity is derived from historical
  co-engagement; items added after training have no neighbours and cannot be recommended
  until the next refresh.
- **Not an engagement-maximisation system.** α is deliberately set below the accuracy
  optimum. Optimising engagement alone converges on the popularity chart.

## Data

| Field | Value |
|---|---|
| Interactions | 100,003 raw → **99,287** after density filtering |
| Users | 943 |
| Items | 1,349 |
| Density | 7.8% |
| Period | 1997-09-20 → 1998-04-22 |
| Positive threshold | Rating ≥ 4 |

### Temporal split

| Split | Interactions | Window |
|---|---:|---|
| Train | 69,501 | to 1998-02-09 |
| Validation | 9,929 | 1998-02-09 → 1998-03-06 |
| **Test (sealed)** | 19,857 | from 1998-03-06 |

**Cold start is reported, not filtered.** The sealed split contains 18 items and 205 users
never seen in training. They are unrecommendable by construction and they bound achievable
recall; removing them would inflate every metric.

## Evaluation

Sealed temporal split, k = 10.

| Arm | P@10 | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |
|---|---:|---:|---:|---:|---:|
| Most popular | **0.1171** | **0.0920** | **0.1463** | 5.1% | 7.92 |
| **Hybrid (α = 0.5)** | 0.1110 | 0.0723 | 0.1341 | **11.8%** | 8.42 |
| Item-based CF | 0.0195 | 0.0113 | 0.0196 | **36.9%** | **10.86** |
| Random | 0.0073 | 0.0037 | 0.0080 | 44.9% | 11.55 |

### The finding

**Most-popular beats every personalised arm on every accuracy metric.** That is not an
artefact of this corpus — it is the well-documented behaviour of popularity baselines on
ranking metrics, and it is the reason a recommender project that reports only precision can
be comprehensively wrong about its own value.

It surfaces **5.1% of the catalogue**: the same sixty-odd titles to every user, all of which
they already know. Judged as a discovery product it fails completely while passing its metric.

**Item CF covers 36.9%** at nearly three extra bits of novelty and ranks the long tail badly —
it finds the catalogue and cannot order it.

**The hybrid is the shipped compromise:** −8% NDCG against most-popular, **+2.3× coverage**.

### The α frontier

| α | P@10 | NDCG@10 | Coverage | Novelty |
|---:|---:|---:|---:|---:|
| 0.00 | 0.0270 | 0.0305 | 34.4% | 10.93 |
| 0.20 | 0.0581 | 0.0926 | 18.8% | 8.97 |
| 0.35 | 0.0662 | 0.0980 | 13.7% | 8.62 |
| **0.50** | **0.0703** | **0.0958** | **10.5%** | **8.41** |
| 0.65 | 0.0757 | 0.0997 | 8.3% | 8.24 |
| 0.80 | 0.0784 | 0.0980 | 6.5% | 8.12 |
| 1.00 | 0.0635 | 0.0887 | 5.3% | 7.93 |

*(Validation split.)*

NDCG is **nearly flat between α = 0.35 and 0.80** while coverage falls by half. Almost all the
accuracy is bought by the first increment of popularity weight; the rest buys concentration
only. α = 0.5 sits in that flat region on the high-coverage side.

**α is a product decision and is recorded as one.** Tuning it to maximise NDCG returns the
popularity chart; tuning it to maximise coverage returns noise. Neither is an acceptable
automated objective.

## Ethical considerations

**Popularity bias is self-reinforcing.** Recommending popular items generates more
interactions with them, which raises their popularity, which raises their recommendation
rate. Left unchecked the catalogue collapses to a head of a few dozen titles. The coverage
floor is the control against that feedback loop, and it is a **CI-enforced guardrail** rather
than a monitored metric.

**Long-tail equity.** Catalogue owners whose items sit outside the head depend on a discovery
surface that reaches them. A pure-accuracy system economically disadvantages them, and does so
invisibly, because every accuracy metric improves as it happens.

**Filter bubbles.** Item-based CF reinforces existing preference. Novelty is reported as a
first-class metric partly for this reason.

**No demographic features.** The model consumes only anonymous interaction identifiers.

## Monitoring

| Signal | Reference | Warn | Breach | Route |
|---|---|---|---|---|
| **Catalogue coverage** | 11.8% | < 10% | < 8% | Owner, page |
| NDCG@10 | 0.1341 | < 0.11 | < 0.09 | Owner |
| Mean novelty | 8.42 bits | < 7.8 | < 7.4 | Owner |
| Head concentration (top-50 share of impressions) | — | > 60% | > 75% | Owner |
| Cold-item share of catalogue | — | > 15% | > 25% | Owner |

Coverage is the highest-severity signal. An optimisation that raises accuracy by concentrating
on blockbusters would otherwise register as an improvement everywhere else.

## Fallback and rollback

**Fallback:** the popularity ranking. Higher accuracy, no personalisation, no similarity
matrix. Always available, and honest about what it is.

**Rollback:** set `model.popularity_weight: 1.0`. No artefact swap.

## Retraining

| Field | Value |
|---|---|
| Trigger | Nightly similarity refresh |
| **Auto-promote** | **No** |
| Acceptance test | NDCG no worse than 10% below incumbent; **coverage ≥ 10%**; novelty within 0.5 bits; cold-item share reported |

The acceptance test is deliberately two-sided. A candidate that improves NDCG by collapsing
coverage is rejected, because that candidate is the popularity chart wearing the engine's name.

## Change log

| Version | Change | NDCG@10 | Coverage |
|---|---|---:|---:|
| 2.2.0 | Hybrid blend with rank normalisation; α frontier published | 0.1341 | 11.8% |
| 2.1.0 | Coverage and novelty added to the evaluation surface | 0.0196 | 36.9% |
| 2.0.0 | Temporal split replacing random; shrinkage added | — | — |
| 1.0.0 | Correlation similarity, inspected by eye, no evaluation | — | — |
