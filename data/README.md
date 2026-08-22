# Data

## Interaction log — `raw/interactions.tsv`

| Field | Value |
|---|---|
| Interactions | 100,003 raw → **99,287** after density filtering |
| Users | 944 → 943 |
| Items | 1,682 → 1,349 |
| Density | **7.8%** |
| Period | 1997-09-20 → 1998-04-22 |
| Format | Tab-separated: `user_id`, `item_id`, `rating` (1–5), `timestamp` |
| Committed | Yes — 2 MB |

## Catalogue — `raw/catalogue.csv`

`item_id` to `title`. Used for reporting only; the model never sees a title. Similarity comes
entirely from co-engagement, which is why the model card forbids reading it as a quality
signal.

## The shape of the problem

| Statistic | Items | Users |
|---|---:|---:|
| Median interactions | 27 | 65 |
| 25th percentile | 6 | 33 |
| Maximum | 584 | 737 |
| Mean | 59.5 | 105.9 |

**The item distribution is severely long-tailed**: the median item has 27 interactions and the
most popular has 584. A quarter of items have six or fewer.

That single fact drives three design decisions:

1. **Shrinkage** — an item with six interactions can show a raw cosine of 1.0 against another
   with six, on three shared users. That is coincidence, not similarity.
2. **A co-rating floor** — pairs below five shared raters are zeroed outright.
3. **Coverage as a first-class metric** — the tail is most of the catalogue, and a system that
   never reaches it is a popularity chart.

## Density filtering

Users and items below five interactions are removed **iteratively**. Dropping sparse items can
push a user below the floor and vice versa; a single pass leaves the matrix in exactly the
state the filter was meant to prevent. The loop runs to convergence and logs how many
iterations it took.

716 interactions and 333 items are removed. The removed items are unrecommendable in any case —
there is no evidence to place them in a neighbourhood.

## Temporal splitting

| Split | Interactions | Window |
|---|---:|---|
| Train | 69,501 | to 1998-02-09 |
| Validation | 9,929 | 1998-02-09 → 1998-03-06 |
| **Test (sealed)** | 19,857 | from 1998-03-06 |

**A random split leaks and the leak is large.** A recommender is always used to predict the
future from the past. Splitting at random hands the model interactions that occurred *after*
the ones it is scored on, letting it learn from a future it would not have had.

The split point is a global timestamp quantile rather than per-user, because the production
system is retrained on a schedule and serves every user from one snapshot.

### Cold start

The sealed split contains **18 items and 205 users** never seen in training. They cannot be
served by a model fitted before the boundary.

They are **reported, not filtered**. That share is a hard ceiling on achievable recall, and
excluding it would flatter every metric while hiding the single most common real-world failure
of a batch-refreshed recommender.

## Positive threshold

Ratings ≥ 4 count as positives for ranking evaluation.

An item a user rated two stars was **seen and disliked**. It is information about the user —
and it is used as such in the similarity computation — but it is not something the engine
should have surfaced, so it is not a recommendation target.

## Known limitations

1. **Explicit ratings, not implicit engagement.** Production systems mostly see plays, dwell
   time, and skips. Explicit ratings are sparser and are biased toward strong opinions.
2. **Seven months.** Too short to observe seasonality or genuine long-term preference drift.
3. **No item metadata.** No genre, no creator, no release date — so there is no content-based
   path for cold items, which is the standard remedy.
4. **No context.** Time of day, device, and session are all absent, and all matter for
   discovery.
5. **A small catalogue.** 1,349 items. Coverage percentages do not transfer directly to a
   catalogue of hundreds of thousands, where the head is proportionally far smaller.
