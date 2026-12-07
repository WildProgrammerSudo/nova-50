from nova.memory.store import MemoryStore

def test_memory_roundtrip(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.add("c1", "user", "سلام")
    assert store.recent("c1") == [{"role": "user", "content": "سلام"}]
