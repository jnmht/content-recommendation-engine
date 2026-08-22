"""Content Recommendation Engine.

Item-based collaborative filtering over a sparse user-item interaction matrix,
serving personalised catalogue discovery.

This is the portfolio's unsupervised workstream, and that changes what
evaluation means. There is no per-example correctness signal: nothing in the
data says whether recommending item B to a user who liked item A was right.

Two consequences shape every design decision here:

1. **Evaluation must be extrinsic and planned before training.** The measure is
   whether a held-out future interaction is recovered, not whether a similarity
   score looks plausible. Inspecting a list of "similar" titles and finding them
   agreeable is not evaluation — it is confirmation bias with a dataframe.

2. **Accuracy is not the whole objective.** A recommender that only ever
   suggests the ten most popular items scores well on ranking metrics and adds
   nothing: the user already knows those titles. Catalogue coverage and novelty
   are reported alongside precision, because a discovery product that surfaces
   no discoveries has failed at its purpose while passing its metric.
"""

__version__ = "2.2.0"

__all__ = ["__version__"]
