from gateway.cache import ResultCache, cache_key


def test_key_depends_on_exact_text_and_version():
    key = cache_key("some text", "v1")
    assert key == cache_key("some text", "v1")
    assert key != cache_key("some  text", "v1")
    assert key != cache_key("some text", "v2")
    assert "some" not in key


def test_entries_expire():
    now = [0.0]
    cache = ResultCache(10, 60, clock=lambda: now[0])
    cache.put("k", {"a": 1})
    now[0] = 59.9
    assert cache.get("k") == {"a": 1}
    now[0] = 60.0
    assert cache.get("k") is None
    assert len(cache) == 0


def test_least_recently_used_is_removed_first():
    cache = ResultCache(2, 60)
    cache.put("a", {})
    cache.put("b", {})
    cache.get("a")
    cache.put("c", {})
    assert cache.get("b") is None
    assert cache.get("a") == {} and cache.get("c") == {}


def test_callers_cannot_change_stored_values():
    cache = ResultCache(2, 60)
    original = {"a": [1]}
    cache.put("k", original)
    original["a"].append(2)
    cache.get("k")["a"].append(3)
    assert cache.get("k") == {"a": [1]}
