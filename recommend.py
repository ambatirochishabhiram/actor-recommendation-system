import argparse
import json
from pathlib import Path

from recommender import evaluate_recommender, load_ratings, recommend_for_user


def main() -> None:
    parser = argparse.ArgumentParser(description='Recommend actors for a user using TruncatedSVD')
    parser.add_argument('--user', required=True)
    args = parser.parse_args()

    df = load_ratings(Path('data/ratings.csv'))
    result = evaluate_recommender(df, top_k=5)
    recommendations = recommend_for_user(result['artifacts'], args.user, top_k=5)
    print(json.dumps({'user_id': args.user, 'top_5_recommendations': recommendations}, indent=2))


if __name__ == '__main__':
    main()
