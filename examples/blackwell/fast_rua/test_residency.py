"""CPU-only checks for native lookup and exact lease ownership."""

from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase

from rua_engine.residency import attach


class Pool:
    def __init__(self):
        self.free = 145

    def get_num_free_blocks(self):
        return self.free

    def touch(self, blocks):
        for b in blocks:
            assert b.ref_cnt == 0
            b.ref_cnt += 1
            self.free -= 1

    def free_blocks(self, blocks):
        for b in blocks:
            assert b.ref_cnt == 1
            b.ref_cnt -= 1
            self.free += 1


class LeaseTests(TestCase):
    def setUp(self):
        class MambaManager:
            pass

        class Cache:
            def get_computed_blocks(self, r):
                self.calls += 1
                return self.answer

            def allocate_slots(self, r):
                return True if self.block_pool.free >= self.need else None

        class Scheduler:
            def schedule(self):
                return []

            def _free_request(self, req):
                return 42

            def _update_request_as_session(self, session, change):
                return change

        attach(Scheduler, Cache, Path("."), lambda *a, **kw: None)
        self.cache = c = Cache()
        self.host = Scheduler()
        self.host.kv_cache_manager = c
        self.host.requests = {}
        c.calls = 0
        c.need = 0
        c.block_pool = Pool()
        c.coordinator = NS(single_type_managers=[MambaManager(), object()])
        self.child = NS(request_id="branch-1", cache_salt="rua-session")
        self.parent = NS(request_id="rt-1", cache_salt="rua-session")
        self.pages = [NS(ref_cnt=0, block_id=n, is_null=False) for n in range(3)]
        c.answer = NS(blocks=[self.pages[:2], self.pages[2:]]), 7904, False

    def test_fresh_lookup_at_handoff(self):
        c = self.cache
        c.get_computed_blocks(self.child)
        self.assertEqual(c.block_pool.free, 142)
        c.answer = NS(blocks=[[], []]), 0, False
        new = NS(request_id="branch-2", cache_salt="rua-session")
        self.assertIs(c.get_computed_blocks(new), c.answer)
        self.assertEqual(c.calls, 2)
        self.assertEqual(c.block_pool.free, 145)

    def test_capacity_reclaims_attention_first(self):
        c = self.cache
        c.get_computed_blocks(self.child)
        c.need = 143
        self.assertTrue(c.allocate_slots(self.child))
        self.assertEqual([b.ref_cnt for b in self.pages], [1, 1, 0])
        self.host._update_request_as_session(self.parent, 1)
        self.assertEqual(c.block_pool.free, 145)

    def test_tight_pool_and_cleanup(self):
        c = self.cache
        c.get_computed_blocks(self.child)
        c.need = 145
        self.assertTrue(c.allocate_slots(self.child))
        self.assertEqual(self.host._free_request(self.parent), 42)
        self.assertEqual(c.block_pool.free, 145)

    def test_competing_work_reclaims_lease(self):
        c = self.cache
        c.get_computed_blocks(self.child)
        c.allocate_slots(self.parent)
        self.assertEqual(c.block_pool.free, 145)

    def test_live_and_null_pages_are_never_touched(self):
        self.pages[0].ref_cnt = 2
        self.pages[1].is_null = True
        self.cache.get_computed_blocks(self.child)
        self.assertEqual([b.ref_cnt for b in self.pages], [2, 0, 1])
        self.host._free_request(self.parent)
        self.assertEqual([b.ref_cnt for b in self.pages], [2, 0, 0])
