"""Interactive cold-start onboarding: rate five or more existing dishes."""

from __future__ import annotations

import argparse

import pandas as pd

from foodrec import CollaborativeRecommender, ContentRecommender, HybridRecommender, load_data


def _read_integer(prompt: str, minimum: int, maximum: int | None = None) -> int:
    while True:
        try:
            value = int(input(prompt).strip())
        except ValueError:
            print("Please enter a whole number.")
            continue
        if value < minimum or (maximum is not None and value > maximum):
            if maximum is None:
                print(f"Enter a value of at least {minimum}.")
            else:
                print(f"Enter a value between {minimum} and {maximum}.")
            continue
        return value


def _choose_recipe(candidates: pd.DataFrame, already_rated: set[int]) -> tuple[int, str]:
    while True:
        query = input("Search for a dish by name: ").strip()
        if not query:
            print("Enter at least one word from a dish name.")
            continue
        matches = candidates[
            candidates["name"].fillna("").str.contains(query, case=False, regex=False)
        ].head(10)
        if matches.empty:
            print("No matching dish was found. Try a broader search.")
            continue

        shown = matches.reset_index(drop=True)
        for number, row in enumerate(shown.itertuples(), start=1):
            marker = " (already rated)" if int(row.id) in already_rated else ""
            print(f"  {number}. {row.name}{marker}")
        choice = _read_integer("Choose a dish number: ", 1, len(shown))
        selected = shown.iloc[choice - 1]
        recipe_id = int(selected["id"])
        if recipe_id in already_rated:
            print("Choose a dish you have not rated yet.")
            continue
        return recipe_id, str(selected["name"])


def collect_ratings(candidates: pd.DataFrame) -> dict[int, float]:
    """Collect the explicit history needed to personalize a new user."""

    print("\nCold-start setup")
    print("Rate at least five existing dishes from 1 (dislike) to 5 (love).")
    count = _read_integer("How many dishes would you like to rate? (minimum 5): ", 5)
    ratings: dict[int, float] = {}
    for position in range(1, count + 1):
        print(f"\nDish {position} of {count}")
        recipe_id, name = _choose_recipe(candidates, set(ratings))
        rating = _read_integer(f"Your rating for '{name}' (1-5): ", 1, 5)
        ratings[recipe_id] = float(rating)
    return ratings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--recommendations", type=int, default=10)
    parser.add_argument("--max-features", type=int, default=15_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Loading recipe and rating data...")
    recipes, interactions = load_data(args.data_dir)

    print("Preparing dishes with enough community rating history...")
    collaborative = CollaborativeRecommender().fit(interactions, recipes)
    candidates = recipes.loc[
        recipes["id"].isin(collaborative.eligible_recipe_ids), ["id", "name"]
    ].drop_duplicates("id")
    ratings = collect_ratings(candidates)

    print("\nBuilding your ingredient and tag preference profile...")
    content = ContentRecommender(max_features=args.max_features).fit(recipes)
    hybrid = HybridRecommender(content, collaborative)
    recommendations = hybrid.recommend(ratings, k=args.recommendations)

    print("\nYour recommendations")
    display = recommendations.copy()
    display.index = range(1, len(display) + 1)
    display["score"] = display["score"].map(lambda score: f"{score:.3f}")
    print(display[["name", "score"]].to_string())


if __name__ == "__main__":
    main()
