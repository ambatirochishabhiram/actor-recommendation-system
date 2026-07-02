from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from recommender import evaluate_recommender, load_ratings


def main() -> None:
    df = load_ratings(Path('data/ratings.csv'))
    result = evaluate_recommender(df, top_k=5)
    metrics = result['metrics']
    assert metrics['dataset_size'] == 288
    assert metrics['user_count'] == 48
    assert metrics['actor_count'] == 18
    assert metrics['holdout_size'] == 48
    assert metrics['hit_rate_at_5'] >= 0.95
    assert metrics['recall_at_5'] >= 0.95
    print('actor-recommendation-svd verification passed')


if __name__ == '__main__':
    main()
