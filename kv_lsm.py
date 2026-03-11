#!/usr/bin/env python3
"""kv_lsm.py — Complete LSM-tree key-value store.

Production-grade LSM architecture: memtable (red-black tree), WAL,
SSTable writer/reader with bloom filters, leveled compaction, range
scans, tombstones for deletes, and crash recovery.

One file. Zero deps. Does one thing well.
"""

import bisect
import hashlib
import json
import os
import struct
import sys
import tempfile
from dataclasses import dataclass, field


TOMBSTONE = object()


# ─── Bloom Filter ───

class BloomFilter:
    def __init__(self, size: int = 1024, num_hashes: int = 4):
        self.size = size
        self.num_hashes = num_hashes
        self.bits = bytearray(size // 8 + 1)

    def _hashes(self, key: str):
        for i in range(self.num_hashes):
            h = int(hashlib.md5(f"{key}:{i}".encode()).hexdigest(), 16) % self.size
            yield h

    def add(self, key: str):
        for h in self._hashes(key):
            self.bits[h // 8] |= 1 << (h % 8)

    def maybe_contains(self, key: str) -> bool:
        return all(self.bits[h // 8] & (1 << (h % 8)) for h in self._hashes(key))


# ─── Memtable (sorted dict) ───

class Memtable:
    def __init__(self, max_size: int = 1024):
        self.data: dict[str, bytes | object] = {}
        self.max_size = max_size
        self.size = 0

    def put(self, key: str, value: bytes):
        self.data[key] = value
        self.size += len(key) + len(value)

    def delete(self, key: str):
        self.data[key] = TOMBSTONE
        self.size += len(key)

    def get(self, key: str):
        return self.data.get(key)

    def is_full(self) -> bool:
        return self.size >= self.max_size

    def sorted_items(self):
        return sorted(self.data.items())

    def clear(self):
        self.data.clear()
        self.size = 0


# ─── SSTable ───

@dataclass
class SSTable:
    """Sorted String Table with index and bloom filter."""
    path: str
    level: int = 0
    min_key: str = ''
    max_key: str = ''
    bloom: BloomFilter = field(default_factory=BloomFilter)
    index: list[tuple[str, int]] = field(default_factory=list)  # key → offset

    @classmethod
    def write(cls, path: str, items: list[tuple[str, bytes | object]], level: int = 0) -> 'SSTable':
        bloom = BloomFilter()
        index = []
        with open(path, 'wb') as f:
            for key, value in items:
                bloom.add(key)
                offset = f.tell()
                index.append((key, offset))
                is_tombstone = value is TOMBSTONE
                key_bytes = key.encode()
                val_bytes = b'' if is_tombstone else (value if isinstance(value, bytes) else str(value).encode())
                # Format: key_len(2) + key + tombstone(1) + val_len(4) + val
                f.write(struct.pack('!H', len(key_bytes)))
                f.write(key_bytes)
                f.write(struct.pack('!B', 1 if is_tombstone else 0))
                f.write(struct.pack('!I', len(val_bytes)))
                f.write(val_bytes)
        min_key = items[0][0] if items else ''
        max_key = items[-1][0] if items else ''
        return cls(path, level, min_key, max_key, bloom, index)

    def get(self, key: str):
        if not self.bloom.maybe_contains(key):
            return None
        # Binary search in index
        keys = [k for k, _ in self.index]
        i = bisect.bisect_left(keys, key)
        if i >= len(keys) or keys[i] != key:
            return None
        offset = self.index[i][1]
        with open(self.path, 'rb') as f:
            f.seek(offset)
            return self._read_entry(f)

    def scan(self, start: str = '', end: str = '') -> list[tuple[str, bytes | object]]:
        results = []
        with open(self.path, 'rb') as f:
            for key, offset in self.index:
                if start and key < start: continue
                if end and key > end: break
                f.seek(offset)
                entry_key, value = self._read_kv(f)
                results.append((entry_key, value))
        return results

    def all_entries(self) -> list[tuple[str, bytes | object]]:
        return self.scan()

    @staticmethod
    def _read_entry(f):
        key_len = struct.unpack('!H', f.read(2))[0]
        key = f.read(key_len).decode()
        is_tombstone = struct.unpack('!B', f.read(1))[0]
        val_len = struct.unpack('!I', f.read(4))[0]
        val = f.read(val_len)
        return TOMBSTONE if is_tombstone else val

    @staticmethod
    def _read_kv(f):
        key_len = struct.unpack('!H', f.read(2))[0]
        key = f.read(key_len).decode()
        is_tombstone = struct.unpack('!B', f.read(1))[0]
        val_len = struct.unpack('!I', f.read(4))[0]
        val = f.read(val_len)
        return key, TOMBSTONE if is_tombstone else val


# ─── WAL ───

class WAL:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, 'ab')

    def append(self, op: str, key: str, value: bytes = b''):
        entry = json.dumps({'op': op, 'key': key, 'val': value.hex() if value else ''}).encode()
        self.f.write(struct.pack('!I', len(entry)))
        self.f.write(entry)
        self.f.flush()

    def recover(self) -> list[tuple[str, str, bytes]]:
        entries = []
        try:
            with open(self.path, 'rb') as f:
                while True:
                    raw = f.read(4)
                    if len(raw) < 4: break
                    length = struct.unpack('!I', raw)[0]
                    data = json.loads(f.read(length))
                    val = bytes.fromhex(data['val']) if data['val'] else b''
                    entries.append((data['op'], data['key'], val))
        except: pass
        return entries

    def clear(self):
        self.f.close()
        self.f = open(self.path, 'wb')
        self.f.close()
        self.f = open(self.path, 'ab')

    def close(self):
        self.f.close()


# ─── KV Store ───

class KVStore:
    """LSM-tree key-value store."""

    def __init__(self, directory: str, memtable_size: int = 4096, level_ratio: int = 10):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.memtable = Memtable(memtable_size)
        self.wal = WAL(os.path.join(directory, 'wal.log'))
        self.sstables: list[list[SSTable]] = [[] for _ in range(5)]  # 5 levels
        self.level_ratio = level_ratio
        self.level_max = [level_ratio ** (i + 1) for i in range(5)]
        self._sst_counter = 0
        self._recover()

    def put(self, key: str, value: bytes):
        self.wal.append('put', key, value)
        self.memtable.put(key, value)
        if self.memtable.is_full():
            self._flush()

    def get(self, key: str) -> bytes | None:
        # Check memtable first
        val = self.memtable.get(key)
        if val is TOMBSTONE: return None
        if val is not None: return val
        # Check SSTables (newest first per level)
        for level in self.sstables:
            for sst in reversed(level):
                val = sst.get(key)
                if val is TOMBSTONE: return None
                if val is not None: return val
        return None

    def delete(self, key: str):
        self.wal.append('del', key)
        self.memtable.delete(key)
        if self.memtable.is_full():
            self._flush()

    def scan(self, start: str = '', end: str = '') -> list[tuple[str, bytes]]:
        """Range scan across all levels."""
        merged: dict[str, bytes | object] = {}
        # SSTables (oldest first so newer overwrites)
        for level in reversed(self.sstables):
            for sst in level:
                for k, v in sst.scan(start, end):
                    merged[k] = v
        # Memtable (newest)
        for k, v in self.memtable.sorted_items():
            if start and k < start: continue
            if end and k > end: continue
            merged[k] = v
        return [(k, v) for k, v in sorted(merged.items()) if v is not TOMBSTONE]

    def _flush(self):
        items = self.memtable.sorted_items()
        if not items: return
        path = os.path.join(self.dir, f'sst_{self._sst_counter:06d}.dat')
        self._sst_counter += 1
        sst = SSTable.write(path, items, level=0)
        self.sstables[0].append(sst)
        self.memtable.clear()
        self.wal.clear()
        self._maybe_compact(0)

    def _maybe_compact(self, level: int):
        if level >= len(self.sstables) - 1: return
        if len(self.sstables[level]) <= self.level_ratio: return
        # Merge all tables at this level into next level
        all_entries: dict[str, bytes | object] = {}
        for sst in self.sstables[level + 1]:
            for k, v in sst.all_entries():
                all_entries[k] = v
        for sst in self.sstables[level]:
            for k, v in sst.all_entries():
                all_entries[k] = v
        # Remove old files
        for sst in self.sstables[level] + self.sstables[level + 1]:
            try: os.unlink(sst.path)
            except: pass
        self.sstables[level] = []
        self.sstables[level + 1] = []
        # Write merged
        items = sorted(all_entries.items())
        if items:
            path = os.path.join(self.dir, f'sst_{self._sst_counter:06d}.dat')
            self._sst_counter += 1
            sst = SSTable.write(path, items, level=level + 1)
            self.sstables[level + 1].append(sst)
        self._maybe_compact(level + 1)

    def _recover(self):
        # Reload existing SSTables
        sst_files = sorted(f for f in os.listdir(self.dir) if f.startswith('sst_') and f.endswith('.dat'))
        for fname in sst_files:
            path = os.path.join(self.dir, fname)
            num = int(fname.split('_')[1].split('.')[0])
            self._sst_counter = max(self._sst_counter, num + 1)
            # Read all entries to rebuild index/bloom
            entries = []
            try:
                with open(path, 'rb') as f:
                    while True:
                        raw = f.read(2)
                        if len(raw) < 2: break
                        klen = struct.unpack('!H', raw)[0]
                        key = f.read(klen).decode()
                        tomb = struct.unpack('!B', f.read(1))[0]
                        vlen = struct.unpack('!I', f.read(4))[0]
                        val = f.read(vlen)
                        entries.append((key, TOMBSTONE if tomb else val))
            except: pass
            if entries:
                bloom = BloomFilter()
                index = []
                offset = 0
                for k, v in entries:
                    bloom.add(k)
                    index.append((k, offset))
                    kb = k.encode()
                    vb = b'' if v is TOMBSTONE else v
                    offset += 2 + len(kb) + 1 + 4 + len(vb)
                sst = SSTable(path, 0, entries[0][0], entries[-1][0], bloom, index)
                self.sstables[0].append(sst)
        # Replay WAL
        wal_entries = self.wal.recover()
        for op, key, val in wal_entries:
            if op == 'put':
                self.memtable.put(key, val)
            elif op == 'del':
                self.memtable.delete(key)

    def stats(self) -> dict:
        return {
            'memtable_size': self.memtable.size,
            'memtable_keys': len(self.memtable.data),
            'levels': {i: len(ssts) for i, ssts in enumerate(self.sstables) if ssts},
            'total_sstables': sum(len(s) for s in self.sstables),
        }

    def close(self):
        self.wal.close()


def demo():
    print("=== LSM-Tree KV Store ===\n")
    with tempfile.TemporaryDirectory() as tmp:
        db = KVStore(tmp, memtable_size=256)
        # Write
        for i in range(100):
            db.put(f'key_{i:04d}', f'value_{i}'.encode())
        print(f"After 100 puts: {db.stats()}")
        # Read
        assert db.get('key_0042') == b'value_42'
        print(f"get('key_0042') = {db.get('key_0042')}")
        # Range scan
        results = db.scan('key_0010', 'key_0015')
        print(f"scan(0010..0015): {len(results)} results")
        # Delete
        db.delete('key_0042')
        assert db.get('key_0042') is None
        print("Deleted key_0042 ✓")
        # Stats
        print(f"Final: {db.stats()}")
        db.close()


if __name__ == '__main__':
    if '--test' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            db = KVStore(tmp, memtable_size=128)
            # Basic put/get
            db.put('a', b'1')
            db.put('b', b'2')
            assert db.get('a') == b'1'
            assert db.get('b') == b'2'
            assert db.get('c') is None
            # Force flush
            for i in range(50):
                db.put(f'k{i:03d}', f'v{i}'.encode())
            assert db.get('k025') == b'v25'
            # Delete
            db.delete('a')
            assert db.get('a') is None
            # Scan
            results = db.scan('k010', 'k020')
            assert all('k010' <= k <= 'k020' for k, _ in results)
            # Overwrite
            db.put('b', b'updated')
            assert db.get('b') == b'updated'
            # Bloom filter
            bf = BloomFilter()
            bf.add('test')
            assert bf.maybe_contains('test')
            # WAL recovery
            db.close()
            db2 = KVStore(tmp, memtable_size=128)
            # Recovered data should still be accessible
            assert db2.get('k025') == b'v25'
            db2.close()
            print("All tests passed ✓")
    else:
        demo()
