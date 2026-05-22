import json


def load_articles(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)