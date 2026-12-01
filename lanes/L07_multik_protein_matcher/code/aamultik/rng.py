"""Portable deterministic random numbers (SplitMix64).

The fixture, the family splits and the bootstrap must give the same result on every machine and every
Python / numpy version, so no library generator is used.
"""
import hashlib

_M = (1 << 64) - 1


def substream_seed(seed, *names):
    """Independent seed for a named sub-task (order of calls elsewhere does not matter)."""
    h = hashlib.sha256(("|".join([str(seed)] + [str(n) for n in names])).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


class SplitMix64:
    def __init__(self, seed, *names):
        self.s = (substream_seed(seed, *names) if names else int(seed)) & _M

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & _M
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M
        return z ^ (z >> 31)

    def random(self):
        return (self.next() >> 11) / float(1 << 53)

    def below(self, n):
        if n <= 0:
            raise ValueError("below(n) needs n > 0")
        return self.next() % n

    def randint(self, a, b):
        """integer in [a, b], both included"""
        return a + self.below(b - a + 1)

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def shuffle(self, items):
        """Fisher-Yates, in place; returns the list"""
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]
        return items

    def weighted(self, items, cum_weights):
        """draw one item; cum_weights = increasing cumulative integer weights"""
        x = self.below(cum_weights[-1])
        lo, hi = 0, len(cum_weights) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if x < cum_weights[mid]:
                hi = mid
            else:
                lo = mid + 1
        return items[lo]
