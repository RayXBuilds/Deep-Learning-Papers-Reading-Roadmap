"""Compare whole-utterance and streaming lookahead on fixed hidden states."""
import hashlib
import json
from collections import deque
from pathlib import Path


FRAMES = [(1, 2), (3, 1), (2, -1), (-2, 4), (5, 3), (1, -2), (4, 0)]
WEIGHTS = [(1, 2, -1), (2, -1, 3)]


def offline(frames, weights):
    return [
        tuple(sum(w * frames[t + lag][channel]
                  for lag, w in enumerate(kernel) if t + lag < len(frames))
              for channel, kernel in enumerate(weights))
        for t in range(len(frames))
    ]


def stream(chunks, weights):
    """Yield (output, last available frame index). End of input closes the utterance."""
    width = len(weights[0])
    pending = deque()

    def emit():
        value = tuple(sum(frame[c] * w for frame, w in zip(pending, kernel))
                      for c, kernel in enumerate(weights))
        pending.popleft()
        return value

    last_seen = -1
    for chunk in chunks:
        for frame in chunk:
            last_seen += 1
            pending.append(frame)
            if len(pending) == width:
                yield emit(), last_seen
    while pending:
        yield emit(), last_seen


def measure():
    expected = offline(FRAMES, WEIGHTS)
    results = []
    for size in (1, 3, 7):
        chunks = [FRAMES[i:i + size] for i in range(0, len(FRAMES), size)]
        events = list(stream(chunks, WEIGHTS))
        reset = [value for chunk in chunks for value in offline(chunk, WEIGHTS)]
        errors = [max(abs(a - b) for a, b in zip(value, ref))
                  for value, ref in zip(reset, expected)]
        results.append({
            "chunk_size": size,
            "stream_matches_offline": [value for value, _ in events] == expected,
            "last_seen_at_emission": [t for _, t in events],
            "chunk_reset_wrong_frames": sum(e != 0 for e in errors),
            "chunk_reset_max_error": max(errors),
        })
    return {"frames": FRAMES, "channel_weights": WEIGHTS, "offline": expected,
            "runs": results, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
