"""Pool times: how long clients wait for a task, how long pool members take to deliver, how pools end.

Runs the real helpers and `_complete_pool_sync` from server.py (extracted with ast, side
effects stubbed). Stdlib only.
"""

import ast
import typing
import os
import threading
import time
import unittest
from pathlib import Path

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
HELPERS = ("_times_append", "_note_task_ask", "_note_task_issued", "_note_pool_end", "_pool_times_summary")
CONSTANTS = ("POOL_TIMES_HOURS", "POOL_TIMES_MAX", "_POOL_TIMES", "_POOL_TIMES_LOCK", "_TASK_WAIT_SINCE")


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _extract(names, constants=()):
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants:
            body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id in constants:
            body.append(node)
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"not found in server.py: {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


def _load(extra=None):
    ns = {"time": time, "threading": threading, "Optional": typing.Optional, "log": _Log(),
          "FL_CONFIG": {"IP_TIMEOUT_S": 300}}
    ns.update(extra or {})
    exec(compile(_extract(HELPERS, CONSTANTS), str(SERVER), "exec"), ns)
    return ns


class TaskWaits(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def ask(self, c, t):
        self.ns["_note_task_ask"](c, now=t)

    def test_wait_runs_from_first_ask_to_the_task(self):
        for t in (100.0, 160.0, 220.0, 280.0):
            self.ask("c", t)
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=300.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [(300.0, 200.0)])
        self.assertNotIn("c", self.ns["_TASK_WAIT_SINCE"])

    def test_refetching_the_same_task_is_not_a_new_wait(self):
        pool = {"pool_id": "p"}
        self.ask("c", 100.0)
        self.ns["_note_task_issued"]("c", pool, now=700.0)
        self.ask("c", 710.0)                                # asked again after a failed download
        self.ns["_note_task_issued"]("c", pool, now=712.0)
        self.assertEqual(len(self.ns["_POOL_TIMES"]["waits"]), 1)
        self.assertNotIn("c", self.ns["_TASK_WAIT_SINCE"])
        self.ask("c", 4000.0)                               # next task, from another pool
        self.ns["_note_task_issued"]("c", {"pool_id": "q"}, now=4300.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"][-1], (4300.0, 300.0))

    def test_a_client_that_went_quiet_starts_a_new_wait(self):
        self.ask("c", 0.0)
        self.ask("c", 10_000.0)                             # gone longer than IP_TIMEOUT_S
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=10_060.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [(10_060.0, 60.0)])

    def test_no_ask_records_nothing(self):
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=5.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [])

    def test_stamps_of_clients_that_left_are_pruned(self):
        self.ns["POOL_TIMES_MAX"] = 3
        for i in range(4):
            self.ask(f"gone{i}", 0.0)
        self.ask("here", 1000.0)
        self.assertEqual(set(self.ns["_TASK_WAIT_SINCE"]), {"here"})


class PoolEnds(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def test_member_times_spread_and_completion(self):
        pool = {"pool_id": "p", "activated_at": 1000.0, "submitted_at": {"a": 2200.0, "b": 1600.0},
                "completing_at": 2200.0}
        self.ns["_note_pool_end"](pool, "complete", now=2260.0)
        self.assertEqual(sorted(s for _t, s in self.ns["_POOL_TIMES"]["members"]), [600.0, 1200.0])
        self.assertEqual(self.ns["_POOL_TIMES"]["pools"], [(2260.0, "complete", 600.0, 60.0)])

    def test_pool_that_never_started_only_counts_its_outcome(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["members"], [])
        self.assertEqual(self.ns["_POOL_TIMES"]["pools"], [(3600.0, "dissolved", None, None)])

    def test_bad_record_does_not_raise(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "activated_at": "?", "submitted_at": {"a": 1.0}}, "complete")

    def test_lists_are_capped(self):
        cap = self.ns["POOL_TIMES_MAX"]
        for i in range(cap + 10):
            self.ns["_times_append"]("waits", (float(i), 1.0))
        self.assertEqual(len(self.ns["_POOL_TIMES"]["waits"]), cap)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"][0][0], 10.0)



class MissingDeltas(unittest.TestCase):
    """Members that were handed the task but never delivered, and why."""

    def setUp(self):
        self.ns = _load()

    def reasons(self):
        return sorted(r for _t, r in self.ns["_POOL_TIMES"]["missing"])

    def test_member_still_there_at_the_close_missed_the_deadline(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b"], "submitted_at": {"a": 600.0}}
        self.ns["_note_pool_end"](pool, "partial", now=4600.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["missing"], [(4600.0, "deadline")])

    def test_members_that_left_keep_their_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {},
                "left_why": {"b": "silent", "c": "released"}}
        self.ns["_note_pool_end"](pool, "released", now=4600.0)
        self.assertEqual(self.reasons(), ["deadline", "released", "silent"])

    def test_round_end_replaces_the_deadline_but_not_a_leave_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {"a": 60.0},
                "left_why": {"c": "silent"}}
        self.ns["_note_pool_end"](pool, "partial", now=900.0, missing="roundEnded")
        self.assertEqual(self.reasons(), ["roundEnded", "silent"])

    def test_nobody_handed_the_task_records_nothing(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        pool = {"pool_id": "q", "activated_at": 0.0, "issued_to": ["a"], "submitted_at": {"a": 60.0}}
        self.ns["_note_pool_end"](pool, "complete", now=120.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["missing"], [])

class Summary(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def test_empty(self):
        s = self.ns["_pool_times_summary"](now=0.0)
        self.assertEqual((s["tasks"], s["deltas"], s["pools"], s["waitShare"]), (0, 0, 0, None))
        self.assertIsNone(s["waitForTaskMinutes"])
        self.assertEqual(s["missingDeltas"], {})

    def test_values(self):
        now = 100_000.0
        for m in range(1, 11):                                   # waits of 1..10 min
            self.ns["_times_append"]("waits", (now, 60.0 * m))
        for _ in range(4):                                       # 4 deltas, 60 min each
            self.ns["_times_append"]("members", (now, 3600.0))
        self.ns["_times_append"]("pools", (now, "complete", 300.0, 30.0))
        self.ns["_times_append"]("pools", (now, "partial", None, 90.0))
        self.ns["_times_append"]("pools", (now, "dissolved", None, None))
        self.ns["_times_append"]("waits", (now - 25 * 3600, 99999.0))   # older than the window
        for reason in ("deadline", "silent", "deadline", "released"):
            self.ns["_times_append"]("missing", (now, reason))
        self.ns["_times_append"]("missing", (now - 25 * 3600, "silent"))
        s = self.ns["_pool_times_summary"](now=now)
        self.assertEqual(s["tasks"], 10)
        self.assertEqual(s["waitForTaskMinutes"], {"p50": 6.0, "p90": 10.0, "max": 10.0})
        self.assertEqual(s["activationToDeltaMinutes"], {"p50": 60.0, "p90": 60.0, "max": 60.0})
        self.assertEqual(s["deltaSpreadMinutes"], {"p50": 5.0, "p90": 5.0, "max": 5.0})
        self.assertEqual(s["completionMinutes"], {"p50": 1.5, "p90": 1.5, "max": 1.5})
        self.assertEqual(s["outcomes"], {"complete": 1, "partial": 1, "dissolved": 1})
        self.assertEqual(s["missingDeltas"], {"deadline": 2, "silent": 1, "released": 1})
        # 55 min waiting against 240 min holding a task
        self.assertAlmostEqual(s["waitShare"], round(55 / 295, 3))


class CompletePoolOutcome(unittest.TestCase):
    """_complete_pool_sync records how each completion ended."""

    def _run(self, survivors=None, deltas=2, clients=2, explode=False):
        ns = _load()
        applied = []

        def cross_check(pool):
            if explode:
                raise RuntimeError("disk full")
            return survivors

        ns.update({
            "os": os, "PUB": _Log(), "CROWDGPT_AGG_MODE": "online",
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2}, "POWER_POOL_ID": "power", "POWER": {"SOLO_WEIGHT": 1.0},
            "pool_lock": threading.Lock(), "_apply_lock": threading.Lock(), "pools": {}, "ready_pools": [],
            "_persist_pool_status": lambda pool, status: None, "_persist_pool_removed": lambda pid: None,
            "_run_pool_cross_check": cross_check, "_pub_pool_result": lambda pool, s: None,
            "_pool_delta_stats": lambda s: {"tokens": 100, "optimizerSteps": 500},
            "_any_sparse": lambda s: False, "_merge_pool_deltas": lambda pid, s: "/tmp/merged.delta",
            "_merge_power_solo": lambda pool, s: None, "_wait_no_serving": lambda: None,
            "apply_round_aggregation": lambda entries: applied.extend(entries),
            "_protect_agg_deltas": lambda entries: None, "_release_agg_deltas": lambda entries: None,
            "_persist_agg_queued": lambda entry: None, "_persist_agg_started": lambda batch: None,
            "_persist_agg_finished": lambda batch: None,
            "_online_agg_queue": [], "ONLINE_AGG_MAX_BATCH": 8,
        })
        exec(compile(_extract(("_complete_pool_sync", "_complete_pool_async", "_drain_online_agg_queue")),
                     str(SERVER), "exec"), ns)
        names = ["x", "y", "z"][:clients]
        pool = {"pool_id": "p1", "chunk_idx": 7, "clients": names, "hardware_sig": ("sig", 2),
                "target_steps": 500, "activated_at": time.time() - 3600,
                "deltas": {c: f"/tmp/{c}.delta" for c in names[:deltas]},
                "submitted_at": {c: time.time() - 60 for c in names[:deltas]}}
        ns["pools"]["p1"] = pool
        ns["_complete_pool_async"](pool)
        (_t, outcome, _spread, completion), = ns["_POOL_TIMES"]["pools"]
        self.assertIsNotNone(completion)
        self.assertEqual(pool["outcome"], outcome)
        return outcome, ns, applied

    def test_complete(self):
        outcome, ns, applied = self._run(survivors=[("/tmp/x.delta", 0.5), ("/tmp/y.delta", 0.5)])
        self.assertEqual(outcome, "complete")
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(ns["_POOL_TIMES"]["members"]), 2)

    def test_partial(self):
        outcome, _ns, _a = self._run(survivors=[("/tmp/x.delta", 1.0)], deltas=1)
        self.assertEqual(outcome, "partial")

    def test_discarded(self):
        outcome, _ns, applied = self._run(survivors=[])
        self.assertEqual(outcome, "discarded")
        self.assertEqual(applied, [])

    def test_failed(self):
        outcome, ns, _a = self._run(explode=True)
        self.assertEqual(outcome, "failed")
        self.assertNotIn("p1", ns["pools"])


class PrecisionStats(unittest.TestCase):
    """How much bf16-capable training ran in bf16, why the rest did not, how often FLA-capable
    members ran the fla kernel, and waits by group, as /api/stats reports them under poolTimes."""

    SEQ, BS = 2048, 2

    def setUp(self):
        import logging
        log = logging.getLogger("test_pool_times_precision")
        log.addHandler(logging.NullHandler())
        self.ns = {"time": time, "threading": threading, "Optional": typing.Optional,
                   "log": log, "FL_CONFIG": {"IP_TIMEOUT_S": 300}, "POOL_BF16": "arch",
                   "client_hardware": {}, "CROSS_CHECK": {"TARGET_BATCH_SIZE": self.BS},
                   "MODEL_CONFIG": {"maxSeqLen": self.SEQ}}
        names = HELPERS + ("_fp32_reason", "_task_precision_record", "_note_task_precision",
                           "_gpu_arch_class", "_gpu_card_class", "_compute_cap_for",
                           "_pool_ccs", "_pool_archs", "_pool_cards")
        exec(compile(_extract(names, CONSTANTS), str(SERVER), "exec"), self.ns)

    def card(self, key, gpu, cc, autocast="bf16", **extra):
        hw = {"backend": "CUDA", "gpu": gpu, "compute_cap": cc, "autocast": autocast, "bs": self.BS}
        hw.update(extra)
        self.ns["client_hardware"][key] = hw

    def issue(self, key, pool, now, asked=None, payload=None):
        """What get_task does: record the issue, build the payload, record what the payload carries."""
        if asked is not None:
            self.ns["_note_task_ask"](key, now=asked)
        issued = self.ns["_note_task_issued"](key, pool, now=now)
        if payload is None:
            cc = {"targetAutocast": pool["target_autocast"]}
            if pool.get("target_deltanet_kernel"):
                cc["targetDeltaNetKernel"] = pool["target_deltanet_kernel"]
            payload = {"crossCheck": cc}
        self.ns["_note_task_precision"](key, pool, payload, issued)

    def summary(self, now=1000.0):
        return self.ns["_pool_times_summary"](now=now)

    def pool(self, pid, clients, target, steps=900, **extra):
        """A pool as _activate_pool leaves it, including the fp32 reason it records."""
        p = {"pool_id": pid, "clients": list(clients), "target_autocast": target, "target_steps": steps,
             "hardware_sig": ("CUDA", "", target), **extra}
        if target == "fp32":
            p["fp32_reason"] = self.ns["_fp32_reason"](p)
        return p

    def test_bf16_tasks_and_their_waits_by_group(self):
        self.card("a", "RTX PRO 6000 Blackwell", "sm_120")
        self.card("b", "RTX PRO 6000 Blackwell", "sm_120")
        p = self.pool("p", ["a", "b"], "bf16")
        self.issue("a", p, now=100.0, asked=40.0)
        self.issue("b", p, now=100.0, asked=100.0)
        s = self.summary()
        self.assertEqual(s["bf16Native"]["tasks"], {"bf16": 2, "fp32": 0})
        self.assertEqual(s["bf16Native"]["steps"], {"bf16": 1800, "fp32": 0})
        self.assertEqual(s["bf16Native"]["bf16Share"], {"tasks": 1.0, "steps": 1.0})
        self.assertEqual(s["bf16Native"]["fp32Reasons"], {})
        self.assertEqual(s["waitByGroupMinutes"], {"CUDA-bf16": {"tasks": 2, "p50": 1.0, "p90": 1.0, "max": 1.0}})

    def test_fp32_reasons_follow_the_pool_precision_rule(self):
        self.card("bw1", "RTX PRO 6000 Blackwell", "sm_120")
        self.card("bw2", "RTX PRO 6000 Blackwell", "sm_120")
        self.card("ada", "RTX 4090", "sm_89")
        self.card("t4", "Tesla T4", "sm_75", autocast="fp32")
        p1 = self.pool("p1", ["bw1", "t4"], "fp32")
        self.issue("bw1", p1, now=100.0)
        self.issue("t4", p1, now=100.0)
        self.issue("bw2", self.pool("p2", ["ada", "bw2"], "fp32"), now=110.0)
        self.issue("bw1", self.pool("p3", ["bw2", "bw1"], "fp32", rescue={"open": False, "by": "bw1"}), now=120.0)
        s = self.summary()
        self.assertEqual(s["bf16Native"]["fp32Reasons"],
                         {"fp32_member": 1, "mixed_generation": 1, "rescue_seat": 1})
        # the fp32-native card is not a bf16-native task
        self.assertEqual(s["bf16Native"]["tasks"], {"bf16": 0, "fp32": 3})

    def test_the_reason_is_the_one_recorded_at_activation(self):
        self.card("bw", "RTX PRO 6000 Blackwell", "sm_120")
        self.card("t4", "Tesla T4", "sm_75", autocast="fp32")
        p = self.pool("p", ["bw", "t4"], "fp32")
        p["clients"].remove("t4")        # the fp32 card leaves before bw fetches its task
        self.issue("bw", p, now=100.0)
        self.assertEqual(self.summary()["bf16Native"]["fp32Reasons"], {"fp32_member": 1})

    def test_bf16_off_is_its_own_reason(self):
        self.ns["POOL_BF16"] = "off"
        self.card("a", "RTX 4090", "sm_89")
        self.card("b", "RTX 4090", "sm_89")
        self.issue("a", self.pool("p", ["a", "b"], "fp32"), now=100.0)
        self.assertEqual(self.summary()["bf16Native"]["fp32Reasons"], {"bf16_off": 1})

    def test_power_solo_tasks_are_counted_apart(self):
        self.card("a", "RTX 4090", "sm_89")
        self.card("b", "RTX 4090", "sm_89")
        self.card("c", "RTX 3090", "sm_86")
        self.issue("a", self.pool("solo", ["a"], "bf16", power=True), now=100.0)
        self.issue("b", self.pool("p", ["b", "c"], "fp32"), now=100.0)
        s = self.summary()["bf16Native"]
        self.assertEqual(s["powerSoloTasks"], 1)
        self.assertEqual(s["tasks"], {"bf16": 0, "fp32": 1})
        self.assertEqual(s["bf16Share"], {"tasks": 0.0, "steps": 0.0})

    def test_fla_capable_members_by_kernel_and_cause(self):
        self.card("f1", "RTX 4090", "sm_89", deltanet_kernel="fla")
        self.card("f2", "RTX 4090", "sm_89", deltanet_kernel="fla")
        self.card("t", "RTX 4090", "sm_89", deltanet_kernel="torch")
        self.card("old", "RTX 3090", "sm_86", deltanet_kernel="fla")
        self.issue("f1", self.pool("p1", ["f1", "f2"], "bf16", target_deltanet_kernel="fla"), now=100.0)
        self.issue("f2", self.pool("p2", ["f2", "t"], "bf16", target_deltanet_kernel="torch"), now=100.0)
        self.issue("t", self.pool("p2b", ["f2", "t"], "bf16", target_deltanet_kernel="torch"), now=100.0)
        self.issue("old", self.pool("p3", ["f1", "old"], "fp32", target_deltanet_kernel="torch"), now=100.0)
        s = self.summary()["flaCapable"]
        self.assertEqual(s["tasks"], {"fla": 1, "torch_bf16": 1, "torch_fp32": 1})
        self.assertEqual(s["flaShare"], round(1 / 3, 3))

    def test_the_payload_kernel_is_counted_not_the_pool_field(self):
        self.card("f1", "RTX 4090", "sm_89", deltanet_kernel="fla")
        self.card("f2", "RTX 4090", "sm_89", deltanet_kernel="fla")
        restored = self.pool("r", ["f1", "f2"], "bf16")          # restored: no kernel field on the pool
        self.issue("f1", restored, now=100.0,
                   payload={"crossCheck": {"targetAutocast": "bf16", "targetDeltaNetKernel": "fla"}})
        forced = self.pool("p", ["f1", "f2"], "fp32", target_deltanet_kernel="fla")
        self.issue("f2", forced, now=100.0,                       # the payload turns fla into torch
                   payload={"crossCheck": {"targetAutocast": "fp32", "targetDeltaNetKernel": "torch"}})
        self.assertEqual(self.summary()["flaCapable"]["tasks"], {"fla": 1, "torch_bf16": 0, "torch_fp32": 1})

    def test_v16_pools_leave_the_fla_counts_empty(self):
        self.card("f1", "RTX 4090", "sm_89", deltanet_kernel="fla")
        self.issue("f1", self.pool("p", ["f1"], "bf16"), now=100.0)
        self.assertEqual(self.summary()["flaCapable"],
                         {"tasks": {"fla": 0, "torch_bf16": 0, "torch_fp32": 0}, "flaShare": None})

    def test_refetching_the_same_task_is_one_task(self):
        self.card("a", "RTX 4090", "sm_89")
        p = self.pool("p", ["a"], "bf16")
        self.issue("a", p, now=100.0)
        self.issue("a", p, now=160.0)
        self.assertEqual(len(self.ns["_POOL_TIMES"]["tasks"]), 1)
        self.assertIsNone(self.ns["_note_task_issued"]("a", p, now=200.0))

    def test_rows_older_than_the_window_drop_out(self):
        self.card("a", "RTX 4090", "sm_89")
        self.issue("a", self.pool("p", ["a"], "bf16"), now=0.0)
        self.assertEqual(self.summary(now=25 * 3600.0)["bf16Native"]["tasks"], {"bf16": 0, "fp32": 0})


class GetTaskRecordsThePayload(unittest.TestCase):
    """get_task records a task's precision from the payload it built, for a newly issued task."""

    def test_order_of_calls(self):
        fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "get_task")
        calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id in ("_note_task_issued", "_build_task_payload", "_note_task_precision")]
        calls.sort(key=lambda c: (c.lineno, c.col_offset))
        self.assertEqual([c.func.id for c in calls],
                         ["_note_task_issued", "_build_task_payload", "_note_task_precision"])
        record = calls[2]
        self.assertEqual([a.id for a in record.args if isinstance(a, ast.Name)],
                         ["client_key", "pool", "metadata", "issued"])


class ActivationRecordsTheFp32Reason(unittest.TestCase):
    """The real _activate_pool stores why it chose fp32, for the stats above."""

    NAMES = ("_gpu_arch_class", "_gpu_card_class", "_compute_cap_for", "_pool_ccs", "_pool_archs",
             "_pool_cards", "_client_opt_caps", "_norm_opt", "_pool_target_optimizer",
             "_pool_target_autocast", "_fp32_reason", "_clear_waiting", "_activate_pool")

    class _Pub:
        def event(self, *a, **k):
            pass

    def activate(self, cards):
        import logging
        log = logging.getLogger("test_pool_times_activation")
        log.addHandler(logging.NullHandler())
        base = {"backend": "CUDA", "bs": 2, "vram_gb": 24.0, "optim": "adamw8bit",
                "optim_can_fp32": True, "optim_can_8bit": True, "engram": True}
        hw = {k: {**base, "gpu": g, "compute_cap": cc, "autocast": ac} for k, (g, cc, ac) in cards.items()}
        ns = {"Optional": typing.Optional, "time": time, "log": log, "POOL_BF16": "arch", "ORCH": None,
              "client_hardware": hw, "round_state": {"current_round": 1}, "db": {"tasks": {}}, "_WAITERS": {},
              "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
              "shard_lock": threading.Lock(), "dataset_info": {"initialized": True},
              "_ensure_permutation": lambda: None, "data_position": {"currentChunkIdx": 0},
              "_advance_chunk_pointer": lambda: None, "save_dataset_state": lambda: None,
              "_cohort_seed": lambda pid: 1234, "current_data_shard": {},
              "_persist_pool_activated": lambda pool: None, "PUB": self._Pub(),
              "_throughput_step_cap": lambda pid, clients, steps, precision=None: (steps, None, False, ""),
              "_round_step_cap": lambda pid, clients, steps, precision=None: (steps, ""),
              "_round_time_left_s": lambda: 3600.0,
              "_pool_target_warmup_steps": lambda pool: 0, "_pool_target_lr": lambda pool: 3e-4,
              "MODEL_CONFIG": {"maxSeqLen": 512}, "_engine_counts": lambda pools: {}}
        exec(compile(_extract(self.NAMES), str(SERVER), "exec"), ns)
        keys = list(cards)
        first = hw[keys[0]]
        pool = {"pool_id": "p", "clients": keys, "status": "forming", "created_at": time.time(),
                "hardware_sig": (first["backend"], "", first["autocast"])}
        self.assertTrue(ns["_activate_pool"](pool))
        return pool

    def test_an_fp32_member_is_recorded(self):
        pool = self.activate({"bw": ("RTX PRO 6000 Blackwell", "sm_120", "bf16"),
                              "t4": ("Tesla T4", "sm_75", "fp32")})
        self.assertEqual((pool["target_autocast"], pool["fp32_reason"]), ("fp32", "fp32_member"))

    def test_mixed_generations_are_recorded(self):
        pool = self.activate({"a": ("RTX 4090", "sm_89", "bf16"), "b": ("RTX 3090", "sm_86", "bf16")})
        self.assertEqual((pool["target_autocast"], pool["fp32_reason"]), ("fp32", "mixed_generation"))

    def test_a_bf16_pool_records_no_reason(self):
        pool = self.activate({"a": ("RTX 4090", "sm_89", "bf16"), "b": ("RTX 4090", "sm_89", "bf16")})
        self.assertEqual(pool["target_autocast"], "bf16")
        self.assertNotIn("fp32_reason", pool)


if __name__ == "__main__":
    unittest.main()
