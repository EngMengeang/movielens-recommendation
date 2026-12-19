# MovieLens movie recommendations

Which works better for recommending movies: grouping users by the genres they rate highly, or comparing the movies they liked?

## Results

Averaged over 10 random train/test splits (80% training, 20% hidden). A hidden movie counts as relevant if the user rated it 4 or higher.

| Method | Precision@10 | Recall@10 | NDCG@10 | Different movies recommended |
|---|---|---|---|---|
| Similar users by liked movies | 0.199 | 0.192 | 0.274 | 195 |
| Similar users by genre profile | 0.131 | 0.111 | 0.173 | 152 |
| K-means genre clusters | 0.124 | 0.099 | 0.162 | 64 |
| Most popular movies (baseline) | 0.124 | 0.100 | 0.163 | 51 |

Comparing the movies people liked works clearly best. Summarising each user as 19 genre averages loses most of that detail, and K-means on those averages does no better than recommending popular movies. The clusters overlap heavily (Silhouette Score 0.090).

## Notebooks

| File | Task |
|---|---|
| [`01_preprocessing.ipynb`](01_preprocessing.ipynb) | Clean, split and turn the data into model inputs |
| [`02_eda.ipynb`](02_eda.ipynb) | Explore the data and what it means for the models |
| [`03_clustering.ipynb`](03_clustering.ipynb) | Choose k and describe the clusters |
| [`04_recommendations.ipynb`](04_recommendations.ipynb) | Compare the movies each method recommends to one user |
| [`05_evaluation.ipynb`](05_evaluation.ipynb) | Measure all methods on 10 splits |
| [`recsys.py`](recsys.py) | Shared code: data, split, profiles, recommenders and metrics |

## Run it

Needs Python 3.12 or newer and `curl`.

```bash
pip install -r requirements.txt
jupyter notebook
```

Each notebook runs on its own. The data is downloaded on the first run, so no dataset is stored in this repository.

`ml-latest-small` is a development dataset that GroupLens may change, so a later download could give slightly different numbers.

## Credits

- Started from [Spencer Pao's recommendation system notebook](https://github.com/SpencerPao/Data_Science/tree/main/Recommendation%20Systems) (MIT License, see `LICENSE`).
- Data: [MovieLens](https://grouplens.org/datasets/movielens/). F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
