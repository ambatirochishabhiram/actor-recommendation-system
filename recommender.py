import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD


def load_ratings(data_path: Path) -> pd.DataFrame:
    return pd.read_csv(data_path)


def build_train_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    train_parts = []
    holdout = []
    for user_id, group in df.groupby('user_id'):
        group = group.sort_values(['rating', 'actor'], ascending=[False, True]).reset_index(drop=True)
        holdout.append((user_id, group.iloc[0]['actor']))
        train_parts.append(group.iloc[1:])
    train_df = pd.concat(train_parts, ignore_index=True)
    return train_df, holdout


def fit_svd_recommender(train_df: pd.DataFrame, n_components: int = 4) -> Dict:
    matrix = train_df.pivot_table(index='user_id', columns='actor', values='rating', fill_value=0)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(matrix.values)
    reconstructed = user_factors @ svd.components_
    score_df = pd.DataFrame(reconstructed, index=matrix.index, columns=matrix.columns)
    seen_map = train_df.groupby('user_id')['actor'].apply(set).to_dict()
    return {
        'svd': svd,
        'score_df': score_df,
        'seen_map': seen_map,
        'matrix_index': matrix.index.tolist(),
        'matrix_columns': matrix.columns.tolist(),
    }


def recommend_for_user(artifacts: Dict, user_id: str, top_k: int = 5) -> List[str]:
    score_df = artifacts['score_df']
    seen_map = artifacts['seen_map']
    seen = seen_map.get(user_id, set())
    scores = score_df.loc[user_id].drop(labels=list(seen), errors='ignore').sort_values(ascending=False)
    return list(scores.head(top_k).index)


def evaluate_recommender(df: pd.DataFrame, top_k: int = 5) -> Dict:
    train_df, holdout = build_train_test_split(df)
    artifacts = fit_svd_recommender(train_df, n_components=4)

    hits = 0
    recommendations = {}
    for user_id, held_out_actor in holdout:
        top_items = recommend_for_user(artifacts, user_id, top_k=top_k)
        recommendations[user_id] = top_items
        hits += int(held_out_actor in top_items)

    user_count = len(holdout)
    metrics = {
        'dataset_size': int(len(df)),
        'user_count': int(df['user_id'].nunique()),
        'actor_count': int(df['actor'].nunique()),
        'train_size': int(len(train_df)),
        'holdout_size': int(user_count),
        'hit_rate_at_5': round(hits / user_count, 4),
        'precision_at_5': round((hits / user_count) / top_k, 4),
        'recall_at_5': round(hits / user_count, 4),
    }
    return {'metrics': metrics, 'recommendations': recommendations, 'holdout': holdout, 'artifacts': artifacts}


def save_outputs(result: Dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = result['metrics']
    metrics_path = output_dir / 'metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2))

    sample_users = ['U01', 'U02', 'U03', 'U04']
    sample_recs = [
        {'user_id': user_id, 'top_5_recommendations': result['recommendations'][user_id]}
        for user_id in sample_users
    ]
    (output_dir / 'sample_recommendations.json').write_text(json.dumps(sample_recs, indent=2))
    joblib.dump(result['artifacts']['svd'], output_dir / 'svd_model.joblib')


def train_and_save(data_path: Path, output_dir: Path) -> Dict:
    df = load_ratings(data_path)
    result = evaluate_recommender(df, top_k=5)
    save_outputs(result, output_dir)
    sample_users = ['U01', 'U02', 'U03', 'U04']
    return {
        'metrics': result['metrics'],
        'sample_recommendations': [
            {'user_id': user_id, 'top_5_recommendations': result['recommendations'][user_id]}
            for user_id in sample_users
        ],
    }
