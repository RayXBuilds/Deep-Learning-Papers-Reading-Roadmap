"""Learn paper-style BPE on word counts, then encode held-out words."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def symbols(word):
    return (*word, "</w>")


def merge(tokens, pair):
    result = []
    index = 0
    while index < len(tokens):
        if tokens[index:index + 2] == pair:
            result.append("".join(pair))
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return tuple(result)


def learn(counts, budget):
    vocab = {symbols(word): count for word, count in counts.items()}
    rules = []
    for _ in range(budget):
        pairs = Counter()
        for word, count in vocab.items():
            for pair in zip(word, word[1:]):
                pairs[pair] += count
        if not pairs:
            break
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        rules.append(best)
        vocab = {merge(word, best): count for word, count in vocab.items()}
    return rules


def encode(word, rules):
    tokens = symbols(word)
    for rule in rules:
        tokens = merge(tokens, rule)
    return tokens


def measure():
    train = {"sun": 9, "fish": 8, "sunset": 7, "catfish": 6}
    held_out = "sunfish"
    runs = []
    for budget in (0, 2, 6, 32):
        rules = learn(train, budget)
        pieces = encode(held_out, rules)
        train_inventory = {p for word in train for p in encode(word, rules)}
        runs.append({"budget": budget, "rules": rules, "pieces": pieces,
                     "absent_from_segmented_train": sorted(set(pieces) - train_inventory)})
    return {"train": train, "held_out": held_out, "runs": runs,
            "sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
