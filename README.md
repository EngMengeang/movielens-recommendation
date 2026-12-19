# MovieLens movie recommendations with user clustering

K-means groups users by which genres they rate above or below their own average. Each user is then recommended movies that people in their group liked.

Everything is in [`Recommendation_System.ipynb`](Recommendation_System.ipynb): data exploration (EDA), clustering, recommendations and evaluation.

## Results

Precision@10 and Recall@10, averaged over 10 random train/test splits. A hidden movie counts as relevant if the user rated it 4 or higher.

| Method | Precision@10 | Recall@10 |
|---|---|---|
| Cosine similarity, 50 nearest users | 0.131 | 0.111 |
| K-means clusters | 0.124 | 0.099 |
| Most popular movies (baseline) | 0.124 | 0.100 |

K-means performs about the same as recommending popular movies. The clusters overlap heavily (Silhouette Score 0.090 on the main split).

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Recommendation_System.ipynb
```

The first cell downloads the data, so no dataset is stored in this repository.

## Credits

- Started from [Spencer Pao's recommendation system notebook](https://github.com/SpencerPao/Data_Science/tree/main/Recommendation%20Systems) (MIT License, see `LICENSE`).
- Data: [MovieLens](https://grouplens.org/datasets/movielens/). F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
