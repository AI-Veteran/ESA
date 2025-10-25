import time
from collections import defaultdict, deque


class Telemetry:
    def __init__(self, hist_len=200):
        self._scalars = defaultdict(lambda: {"sum": 0.0, "count": 0, "min": float("inf"), "max": float("-inf")})
        self._history = defaultdict(lambda: deque(maxlen=hist_len))
        self._counters = defaultdict(int)
        self._timers = {}
        self._rows = []

    def record_scalar(self, name, value):
        try:
            v = float(value)
        except Exception:
            return
        s = self._scalars[name]
        s["sum"] += v
        s["count"] += 1
        s["min"] = min(s["min"], v)
        s["max"] = max(s["max"], v)
        self._history[name].append(v)

    def incr(self, name, n=1):
        self._counters[name] += int(n)

    def time_start(self, name):
        self._timers[name] = time.time()

    def time_end(self, name):
        if name in self._timers:
            dur = time.time() - self._timers.pop(name)
            self.record_scalar(name + "_sec", dur)
            return dur
        return None

    def get_recent_mean(self, name):
        h = self._history.get(name)
        if not h:
            return None
        return sum(h) / len(h)

    def get_rate(self, numerator_name, denominator_name):
        num = self._counters.get(numerator_name, 0)
        den = self._counters.get(denominator_name, 0)
        return num / den if den > 0 else 0.0

    def to_row(self, extra=None, reset=True):
        """Build a CSV-ready row from current scalars/counters.

        If reset is True (default) the scalar aggregates and counters are cleared
        after building the row so subsequent calls produce per-period snapshots
        instead of cumulative aggregates.
        """
        row = {}
        for k, v in list(self._scalars.items()):
            if v["count"] > 0:
                row[k + "_mean"] = v["sum"] / v["count"]
                row[k + "_min"] = v["min"]
                row[k + "_max"] = v["max"]
                row[k + "_count"] = v["count"]
        for k, v in list(self._counters.items()):
            row[k] = v
        if extra:
            row.update(extra)
        self._rows.append(row)

        if reset:
            # Clear aggregates (history retained) so next snapshot starts fresh
            self._scalars.clear()
            self._counters.clear()

        return row

    def flush_csv(self, path):
        if not self._rows:
            return
        import csv
        keys = sorted({k for r in self._rows for k in r})
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            if f.tell() == 0:
                writer.writeheader()
            for r in self._rows:
                writer.writerow(r)
        self._rows.clear()


# singleton for convenience
TELEMETRY = Telemetry()