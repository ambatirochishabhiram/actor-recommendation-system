import json
from pathlib import Path
from recommender import train_and_save


def main() -> None:
    result = train_and_save(Path('data/ratings.csv'), Path('outputs'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
