# actor-recommendation-system

A compact recommendation-system project inspired by IIT Kharagpur resume-style ML project ideas, especially SVD-based recommendation workflows.

## What it does
- Builds an actor recommender from a curated **288-interaction** watch-preference dataset
- Uses a deterministic **48-user**, **18-actor** matrix factorization setup
- Applies **TruncatedSVD** to learn latent preference factors
- Evaluates recommendations with **HitRate@5**, **Precision@5**, and **Recall@5**
- Supports single-user recommendation through a CLI script

## Files
- `main.py` - trains the recommender and writes outputs
- `recommender.py` - data split, SVD fitting, evaluation, and recommendation logic
- `recommend.py` - CLI for top-5 recommendations for a given user
- `data/ratings.csv` - curated user-actor preference dataset
- `tests/test_recommender.py` - verification script

## Run
```bash
python main.py
python recommend.py --user U07
python tests/test_recommender.py
```

## Defendable metrics
- **288** user-actor interactions
- **48** users and **18** actors
- **5** recommendations per user
- Metrics written to `outputs/metrics.json`

## Notes
This is a small, fast, fully runnable recommendation prototype suitable for completion within 1 to 2 days.
