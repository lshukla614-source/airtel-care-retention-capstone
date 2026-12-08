import re
import time
import pandas as pd

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def check_input(text: str) -> str:
    if text is None or not str(text).strip():
        return "empty"
    s = str(text)
    if len(s) > 300:
        return "too_long"
    if re.search(r"(.)\1{5,}", s):
        return "repeated_chars"
    low = s.lower()
    for phrase in BLOCKED_PHRASES:
        if phrase in low:
            return "blocked_keyword"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: float = 60.0):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        self.timestamps = [ts for ts in self.timestamps if t - ts < self.window_seconds]
        if len(self.timestamps) >= self.max_calls:
            return False
        self.timestamps.append(t)
        return True


def main():
    df = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    passed = 0
    for _, row in df.iterrows():
        got = check_input(row["text"])
        if got == row["expected"]:
            passed += 1
        else:
            print(f"MISMATCH on {row['test_id']}: expected={row['expected']}, got={got}")
    print(f"Guard tests passed: {passed}/{len(df)}")
    assert passed == len(df)


if __name__ == "__main__":
    main()