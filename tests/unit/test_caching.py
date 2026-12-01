from jobmatcher.caching import LruCache, TtlCache, normalize_text


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_ttl_cache_expires_entries() -> None:
    clock = Clock()
    cache: TtlCache[str, int] = TtlCache(max_entries=4, ttl_s=60, clock=clock)
    cache.put("a", 1)
    clock.now = 59.9
    assert cache.get("a") == 1
    clock.now = 60
    assert cache.get("a") is None


def test_ttl_cache_is_bounded() -> None:
    cache: TtlCache[int, int] = TtlCache(max_entries=2, ttl_s=60, clock=Clock())
    for i in range(3):
        cache.put(i, i)
    assert len(cache) == 2
    assert cache.get(0) is None


def test_normalize_text_collapses_whitespace_and_composes() -> None:
    assert normalize_text("  Brně \n python ") == "Brně python"


def test_ttl_cache_drops_an_expired_entry_when_read() -> None:
    clock = Clock()
    cache: TtlCache[str, int] = TtlCache(max_entries=4, ttl_s=60, clock=clock)
    cache.put("a", 1)
    clock.now = 60
    assert cache.get("a") is None
    assert len(cache) == 0


def test_ttl_cache_prunes_expired_entries_once_per_ttl_on_write() -> None:
    clock = Clock()
    cache: TtlCache[str, int] = TtlCache(max_entries=10, ttl_s=60, clock=clock)
    cache.put("a", 1)
    cache.put("b", 2)
    clock.now = 59
    cache.put("c", 3)
    assert len(cache) == 3
    clock.now = 61
    cache.put("d", 4)
    assert len(cache) == 2
    assert (cache.get("c"), cache.get("d")) == (3, 4)


def test_lru_cache_is_bounded_by_weight() -> None:
    cache: LruCache[str, str] = LruCache(max_entries=10, max_weight=5, weigh=len)
    cache.put("a", "xx")
    cache.put("b", "xx")
    cache.put("a", "xxx")
    assert (len(cache), cache.weight) == (2, 5)
    cache.put("c", "x")
    assert (cache.get("b"), cache.get("a"), cache.get("c")) == (None, "xxx", "x")
    assert cache.weight == 4


def test_lru_cache_keeps_no_value_heavier_than_its_bound() -> None:
    cache: LruCache[str, str] = LruCache(max_entries=10, max_weight=5, weigh=len)
    cache.put("a", "xx")
    cache.put("b", "xxxxxx")
    assert (len(cache), cache.weight, cache.get("b"), cache.get("a")) == (1, 2, None, "xx")
