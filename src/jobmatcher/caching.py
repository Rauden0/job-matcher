import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Hashable

_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _SPACES.sub(" ", unicodedata.normalize("NFC", text)).strip()


def _weightless(_: object) -> int:
    return 0


class LruCache[K: Hashable, V]:
    """At most `max_entries` entries and, with `weigh`, at most `max_weight` in total; the least
    recently used go first, and a value heavier than `max_weight` is not kept at all."""

    def __init__(
        self,
        max_entries: int,
        *,
        max_weight: int | None = None,
        weigh: Callable[[V], int] = _weightless,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self.max_weight = max_weight
        self.weigh = weigh
        self.weight = 0
        self._entries: OrderedDict[K, tuple[int, V]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: K) -> V | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[1]

    def put(self, key: K, value: V) -> None:
        self.delete(key)
        weight = self.weigh(value)
        if self.max_weight is not None and weight > self.max_weight:
            return
        self._entries[key] = (weight, value)
        self.weight += weight
        while len(self._entries) > self.max_entries or self._overweight():
            _, (evicted, _) = self._entries.popitem(last=False)
            self.weight -= evicted

    def delete(self, key: K) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self.weight -= entry[0]

    def delete_where(self, stale: Callable[[V], bool]) -> int:
        keys = [key for key, (_, value) in self._entries.items() if stale(value)]
        for key in keys:
            self.delete(key)
        return len(keys)

    def _overweight(self) -> bool:
        return self.max_weight is not None and self.weight > self.max_weight


class TtlCache[K: Hashable, V]:
    """LRU-bounded, and an entry is served for at most `ttl_s` after it was stored. Expired
    entries are dropped when read, and all of them once per `ttl_s` on a write, so memory held
    after a burst does not wait for LRU eviction."""

    def __init__(
        self,
        max_entries: int,
        ttl_s: float,
        clock: Callable[[], float] = time.monotonic,
        *,
        max_weight: int | None = None,
        weigh: Callable[[V], int] = _weightless,
    ) -> None:
        self.ttl_s = ttl_s
        self.clock = clock
        self._entries: LruCache[K, tuple[float, V]] = LruCache(
            max_entries, max_weight=max_weight, weigh=lambda entry: weigh(entry[1])
        )
        self._next_prune = clock() + ttl_s

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def weight(self) -> int:
        return self._entries.weight

    def get(self, key: K) -> V | None:
        entry = self.get_with_ttl(key)
        return None if entry is None else entry[0]

    def get_with_ttl(self, key: K) -> tuple[V, float] | None:
        """The value and the seconds it is still served for."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        left = entry[0] - self.clock()
        if left <= 0:
            self._entries.delete(key)
            return None
        return entry[1], left

    def put(self, key: K, value: V) -> None:
        now = self.clock()
        if now >= self._next_prune:
            self.prune()
        self._entries.put(key, (now + self.ttl_s, value))

    def delete(self, key: K) -> None:
        self._entries.delete(key)

    def prune(self) -> int:
        now = self.clock()
        self._next_prune = now + self.ttl_s
        return self._entries.delete_where(lambda entry: entry[0] <= now)
