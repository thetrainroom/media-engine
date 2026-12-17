"""clear_memory works on machines without Apple's GPU."""

from types import SimpleNamespace

from media_engine.utils import memory


def fake_torch(mps_available: bool, calls: list[str]) -> SimpleNamespace:
    def empty_cache() -> None:
        if not mps_available:
            raise RuntimeError("Cannot execute emptyCache() without MPS backend.")
        calls.append("empty_cache")

    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_available)),
        mps=SimpleNamespace(empty_cache=empty_cache, synchronize=lambda: calls.append("synchronize")),
    )


def test_no_mps_cache_call_without_apples_gpu(monkeypatch):
    calls: list[str] = []
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch(False, calls))
    memory.clear_memory()  # Linux, Windows: must not raise
    assert calls == []


def test_the_mps_cache_is_emptied_on_a_mac(monkeypatch):
    calls: list[str] = []
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch(True, calls))
    memory.clear_memory()
    assert calls == ["empty_cache", "synchronize"]
