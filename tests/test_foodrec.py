import unittest

import pandas as pd

from foodrec.evaluation import leave_one_out_split, ranking_metrics_at_k
from foodrec.recommenders import (
    CollaborativeRecommender,
    ContentRecommender,
    HybridRecommender,
)


def sample_recipes():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "name": [
                "tomato pasta",
                "tomato soup",
                "cheese pasta",
                "apple pie",
                "berry pie",
                "fruit salad",
            ],
            "ingredients": [
                "['tomato', 'pasta']",
                "['tomato', 'broth']",
                "['cheese', 'pasta']",
                "['apple', 'pastry']",
                "['berry', 'pastry']",
                "['apple', 'berry']",
            ],
            "tags": ["['dinner']"] * 3 + ["['dessert']"] * 3,
            "description": ["savory"] * 3 + ["sweet"] * 3,
        }
    )


def sample_interactions():
    rows = []
    user_ratings = {
        10: [5, 5, 4, 1, 1, 2],
        11: [5, 4, 5, 1, 2, 1],
        12: [1, 1, 2, 5, 5, 4],
        13: [2, 1, 1, 5, 4, 5],
    }
    for user, ratings in user_ratings.items():
        for day, (recipe_id, rating) in enumerate(zip(range(1, 7), ratings), 1):
            rows.append(
                {
                    "user_id": user,
                    "recipe_id": recipe_id,
                    "rating": rating,
                    "date": f"2024-01-{day:02d}",
                }
            )
    return pd.DataFrame(rows)


class RecommenderTests(unittest.TestCase):
    def test_ranking_metrics_at_k(self):
        metrics = ranking_metrics_at_k([9, 2, 3], {2, 7}, k=3)
        self.assertAlmostEqual(metrics["Precision"], 1 / 3)
        self.assertAlmostEqual(metrics["Recall"], 1 / 2)
        self.assertAlmostEqual(metrics["MAP"], 0.25)
        self.assertGreater(metrics["NDCG"], 0)
        self.assertLess(metrics["NDCG"], 1)

    def test_recommenders_return_unseen_items(self):
        recipes = sample_recipes()
        interactions = sample_interactions()
        profile = {1: 5, 2: 5, 4: 1}
        content = ContentRecommender(max_features=100, min_df=1).fit(recipes)
        collaborative = CollaborativeRecommender(
            min_user_ratings=1, min_item_ratings=1, n_neighbors=2
        ).fit(interactions, recipes)
        hybrid = HybridRecommender(content, collaborative, candidate_count=6)

        for result in [
            content.recommend_for_profile(profile, k=2),
            collaborative.recommend_from_ratings(profile, k=2),
            hybrid.recommend(profile, k=2),
        ]:
            self.assertEqual(len(result), 2)
            self.assertFalse(set(result["recipe_id"]).intersection(profile))

    def test_leave_one_out_keeps_history(self):
        train, holdout = leave_one_out_split(
            sample_interactions(),
            evaluation_users=2,
            min_history=5,
            min_item_ratings=1,
            random_state=1,
        )
        self.assertEqual(len(holdout), 2)
        for user_id in holdout["user_id"]:
            self.assertGreaterEqual((train["user_id"] == user_id).sum(), 5)


if __name__ == "__main__":
    unittest.main()
