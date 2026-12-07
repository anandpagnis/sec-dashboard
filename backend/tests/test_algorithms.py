import asyncio
import itertools

import pytest

from agent.algorithms import LRUCache, TokenBucket, hungarian


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


async def test_token_bucket_allows_a_burst_then_waits_at_the_rate():
    clock = FakeClock()
    bucket = TokenBucket(rate=2, capacity=2, clock=clock, sleep=clock.sleep)
    for _ in range(4):
        await bucket.acquire()
    # Two immediate, then one every half second.
    assert clock.slept == [pytest.approx(0.5), pytest.approx(0.5)]
    assert clock.now == pytest.approx(1.0)


async def test_token_bucket_refills_over_time():
    clock = FakeClock()
    bucket = TokenBucket(rate=10, capacity=1, clock=clock, sleep=clock.sleep)
    await bucket.acquire()
    clock.now += 0.2  # two tokens' worth, capped at one
    await bucket.acquire()
    assert clock.slept == []


def test_token_bucket_works_across_event_loops():
    bucket = TokenBucket(rate=1000)
    asyncio.run(bucket.acquire())
    asyncio.run(bucket.acquire())  # a lock bound to the first loop would fail here


def test_lru_cache_evicts_least_recently_used():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1      # "a" is now most recent
    cache.put("c", 3)               # evicts "b"
    assert "b" not in cache and cache.keys() == ["c", "a"]
    cache.put("a", 10)
    assert cache.get("a") == 10 and len(cache) == 2
    assert (cache.hits, cache.misses) == (2, 0)
    assert cache.get("zzz") is None and cache.misses == 1


def brute_force(cost):
    rows, cols = len(cost), len(cost[0])
    best = None
    if rows <= cols:
        for perm in itertools.permutations(range(cols), rows):
            total = sum(cost[r][c] for r, c in enumerate(perm))
            best = total if best is None else min(best, total)
    else:
        for perm in itertools.permutations(range(rows), cols):
            total = sum(cost[r][c] for c, r in enumerate(perm))
            best = total if best is None else min(best, total)
    return best


@pytest.mark.parametrize("cost", [
    [[4, 1, 3], [2, 0, 5], [3, 2, 2]],
    [[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12]],          # more columns than rows
    [[7, 3], [2, 9], [5, 5], [1, 8]],                      # more rows than columns
    [[-0.9, -0.2, 0], [-0.1, -0.8, -0.85], [0, -0.7, -0.6]],  # maximizing similarity as negative cost
])
def test_hungarian_matches_brute_force(cost):
    pairs = hungarian(cost)
    assert len(pairs) == min(len(cost), len(cost[0]))
    assert len({r for r, _ in pairs}) == len({c for _, c in pairs}) == len(pairs)
    assert sum(cost[r][c] for r, c in pairs) == pytest.approx(brute_force(cost))


def test_hungarian_beats_greedy_when_greedy_is_trapped():
    # Greedy takes the single best pair (0,0)=0.9 and is left with (1,1)=0.1: total 1.0.
    # Optimal pairs (0,1) and (1,0): 0.85 + 0.8 = 1.65.
    similarity = [[0.9, 0.85], [0.8, 0.1]]
    pairs = hungarian([[-s for s in row] for row in similarity])
    assert pairs == [(0, 1), (1, 0)]


def test_hungarian_empty():
    assert hungarian([]) == []
