"""One sequential Orig stream and one FIFO of previously harvested states."""

from collections import deque


class ReentryBuffer:
    def __init__(self, rows, max_clean):
        self.rows = rows
        self.max_clean = max_clean
        self.cursor = 0
        self.queue = deque()
        self.orig = set()
        self.clean = set()
        self.harvested = set()

    def plan(self, slots):
        clean = [self.queue.popleft()[0] for _ in range(min(self.max_clean, len(self.queue)))]
        stop = self.cursor + slots - len(clean)
        orig = self.rows[self.cursor : stop]
        assert len(orig) + len(clean) == slots
        self.cursor = stop
        for row in clean:
            assert row["id"] in self.orig and row["id"] not in self.clean
            self.clean.add(row["id"])
        for row in orig:
            assert row["id"] not in self.orig
            self.orig.add(row["id"])
        return [(row, "clean") for row in clean] + [(row, "problem") for row in orig]

    def push(self, row, match):
        if self.max_clean == 0:
            return
        from .prompts import views

        assert row["id"] in self.orig and row["id"] not in self.harvested
        self.harvested.add(row["id"])
        self.queue.append((views(row, match), match))
