"""Compare supervised support ranking with a two-hop answer check."""
import hashlib
import json
from pathlib import Path


def ranking_loss(scores, gold, margin=1):
    return sum(max(0, margin - scores[gold] + score)
               for i, score in enumerate(scores) if i != gold)


def best(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def second_scores(facts, first):
    person = facts[first][1]
    return [3 if subject == person else 0 for subject, _ in facts]


def answer_scores(room):
    return [int(room == name) for name in ("east", "west")]


def evaluate(first_scores, other_room):
    facts = [("key", "lin"), ("book", "chen"),
             ("lin", "east"), ("chen", other_room)]
    # Free inference uses the selected fact, including any first-hop mistake.
    first = best(first_scores)
    second = best(second_scores(facts, first))
    scores = answer_scores(facts[second][1])
    # Supervised losses receive the annotated prefix at each stage.
    gold_first, gold_second, gold_answer = 0, 2, 0
    losses = [ranking_loss(first_scores, gold_first),
              ranking_loss(second_scores(facts, gold_first), gold_second),
              ranking_loss(answer_scores(facts[gold_second][1]), gold_answer)]
    return {
        "first_scores": first_scores, "other_room": other_room,
        "path": [first + 1, second + 1], "answer": facts[second][1],
        "answer_correct": best(scores) == gold_answer,
        "path_correct": (first, second) == (gold_first, gold_second),
        "losses_with_gold_prefix": losses,
    }


def measure():
    cases = [evaluate(scores, room) for scores in ([3, 2, 0, 0], [2, 3, 0, 0])
             for room in ("east", "west")]
    passed = (
        [row["answer_correct"] for row in cases] == [True, True, True, False]
        and [row["path_correct"] for row in cases] == [True, True, False, False]
        and [row["losses_with_gold_prefix"] for row in cases]
        == [[0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 0, 0]]
    )
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "margin": 1, "gold_path": [1, 3], "gold_answer": "east",
        "cases": cases, "passed": passed,
    }


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
