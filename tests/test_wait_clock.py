"""The wait clock behind the starvation fallback restarts when a member gets its task.

_matchmake lets mismatched peers pair, in forced fp32, once either side has waited
FALLBACK_WAIT_S. A client's wait is stamped in _WAITERS on its first matchmaking poll. The
member whose arrival activated its pool used to keep that stamp through the whole task, so
its next task request counted the task as waiting and the fallback opened on its first
poll: two bf16 cards of different generations were forced to fp32 with no real wait.

These run the real _matchmake and the real _activate_pool from server.py (extracted with
ast, side effects stubbed) on an injected clock, with no sleeps and no hand-edited stamps.
"""

import ast
import logging
import secrets
import threading
import unittest
from pathlib import Path
from typing import Dict, Optional

import pool_policy as POOL_POLICY

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_gpu_arch_class", "_gpu_card_class", "_compute_cap_for", "_pool_ccs", "_pool_archs",
         "_pool_cards", "_client_opt_caps", "_norm_opt", "_pool_target_optimizer", "_hw_signature",
         "_pools_compatible", "_autocast_rank", "_pool_target_autocast", "_mark_waiting",
         "_clear_waiting", "_waited_s", "_matchmake", "_activate_pool")
FALLBACK_S = 90
TASK_S = 300


class _Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def time(self) -> float:
        return self.t


class _Pub:
    def event(self, *a, **k):
        pass


def _load(clock: _Clock, reset_wait: Optional[bool] = True) -> dict:
    log = logging.getLogger("test_wait_clock")
    log.addHandler(logging.NullHandler())
    matchmaking = {"POOL_SIZE": 2, "POOL_OVERFLOW_MAX": 0, "STARVED_ADMIT_S": 600,
                   "FORMING_TIMEOUT_S": 1800, "FALLBACK_WAIT_S": FALLBACK_S}
    if reset_wait is not None:
        matchmaking["RESET_WAIT_ON_ACTIVATION"] = reset_wait
    ns = {
        "Optional": Optional, "Dict": Dict, "time": clock, "secrets": secrets, "log": log,
        "POOL_BF16": "arch", "POOL_POLICY": POOL_POLICY, "ORCH": None, "MATCHMAKING": matchmaking,
        "POWER": {"JOIN_ANY_POOL": False}, "pool_lock": threading.Lock(), "pools": {},
        "client_pool_map": {}, "client_hardware": {}, "round_state": {"current_round": 1},
        "db": {"tasks": {}}, "_WAITERS": {},
        "_persist_pool_created": lambda p: None, "_persist_pool_join": lambda p, c: None,
        "_persist_pool_removed": lambda pid: None, "_starved_peer_waiting": lambda p: False,
        # what the real _activate_pool needs
        "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
        "shard_lock": threading.Lock(), "dataset_info": {"initialized": True},
        "_ensure_permutation": lambda: None, "data_position": {"currentChunkIdx": 0},
        "_advance_chunk_pointer": lambda: None, "save_dataset_state": lambda: None,
        "_cohort_seed": lambda pid: 1234, "current_data_shard": {},
        "_persist_pool_activated": lambda pool: None, "PUB": _Pub(),
        "_throughput_step_cap": lambda pid, clients, steps, precision=None: (steps, None, False, ""),
        "_round_step_cap": lambda pid, clients, steps, precision=None: (steps, ""),
        "_round_time_left_s": lambda: 3600.0,
        "_pool_target_warmup_steps": lambda pool: 0, "_pool_target_lr": lambda pool: 3e-4,
        "MODEL_CONFIG": {"maxSeqLen": 512},
    }
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body}
    if found != set(NAMES):
        raise AssertionError(f"not found in server.py: {sorted(set(NAMES) - found)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)

    def same_actor(pool, ck):
        my_ip = (ns["client_hardware"].get(ck) or {}).get("client_ip")
        return any(c == ck or (my_ip and (ns["client_hardware"].get(c) or {}).get("client_ip") == my_ip)
                   for c in pool["clients"])

    ns["_pool_contains_same_actor"] = same_actor
    base = {"backend": "CUDA", "bs": 2, "vram_gb": 24.0, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "engram": True}
    ns["client_hardware"]["user:a"] = {**base, "gpu": "RTX 4090", "compute_cap": "sm_89", "client_ip": "1.1.1.1"}
    ns["client_hardware"]["user:b"] = {**base, "gpu": "RTX 4090", "compute_cap": "sm_89", "client_ip": "2.2.2.2"}
    ns["client_hardware"]["user:c"] = {**base, "gpu": "RTX 3090", "compute_cap": "sm_86", "client_ip": "3.3.3.3"}
    return ns


class WaitClockAfterATask(unittest.TestCase):
    """a and b (same generation) train one task together; b's arrival activated their pool.
    When they deliver, c (another generation) is alone in a fresh pool, and b comes back."""

    def first_task(self, ns, clock, refetch_while_training=False):
        mm = ns["_matchmake"]
        pa = mm("user:a")
        clock.t += 5
        pb = mm("user:b")                      # b's arrival activates the pool
        self.assertIs(pb, pa)
        self.assertEqual(pa["status"], "training")
        self.assertEqual(pa["target_autocast"], "bf16")
        clock.t += 1
        self.assertIs(mm("user:a"), pa)        # a fetches the task it was waiting for
        if refetch_while_training:
            clock.t += 10
            self.assertIs(mm("user:b"), pa)    # b asks again while its pool trains
        clock.t += TASK_S
        for c in ("user:a", "user:b"):         # both delivered, as submit_delta leaves them
            ns["client_pool_map"].pop(c, None)
        return pa

    def c_alone(self, ns, clock):
        pc = ns["_matchmake"]("user:c")
        self.assertEqual(pc["status"], "forming")
        return pc

    def test_returning_member_does_not_fall_back_at_once(self):
        clock = _Clock()
        ns = _load(clock)
        self.first_task(ns, clock)
        self.assertNotIn("user:b", ns["_WAITERS"])
        pc = self.c_alone(ns, clock)
        clock.t += 1
        pb = ns["_matchmake"]("user:b")
        self.assertNotEqual(pb["pool_id"], pc["pool_id"])
        self.assertEqual((pb["status"], pc["status"]), ("forming", "forming"))
        self.assertLess(ns["_waited_s"]("user:b"), 1.0)

    def test_pair_stays_apart_until_89s_and_forms_at_90s_when_b_polls(self):
        clock = _Clock()
        ns = _load(clock)
        self.first_task(ns, clock)
        pc = self.c_alone(ns, clock)
        t_c = clock.t
        clock.t = t_c + 1
        pb = ns["_matchmake"]("user:b")
        self.assertNotEqual(pb["pool_id"], pc["pool_id"])
        clock.t = t_c + FALLBACK_S - 1
        self.assertEqual(ns["_matchmake"]("user:b")["pool_id"], pb["pool_id"])
        self.assertEqual(ns["_matchmake"]("user:c")["pool_id"], pc["pool_id"])
        clock.t = t_c + FALLBACK_S
        joined = ns["_matchmake"]("user:b")
        self.assertEqual(joined["pool_id"], pc["pool_id"])
        self.assertEqual(joined["status"], "training")
        self.assertEqual(joined["target_autocast"], "fp32")

    def test_pair_forms_at_90s_when_c_polls(self):
        clock = _Clock()
        ns = _load(clock)
        self.first_task(ns, clock)
        self.c_alone(ns, clock)
        t_c = clock.t
        clock.t = t_c + 1
        pb = ns["_matchmake"]("user:b")
        clock.t = t_c + FALLBACK_S - 1
        self.assertEqual(ns["_matchmake"]("user:c")["status"], "forming")
        clock.t = t_c + FALLBACK_S
        joined = ns["_matchmake"]("user:c")
        self.assertEqual(joined["pool_id"], pb["pool_id"])
        self.assertEqual(joined["target_autocast"], "fp32")

    def test_switch_off_reproduces_the_old_instant_fallback(self):
        clock = _Clock()
        ns = _load(clock, reset_wait=False)
        self.first_task(ns, clock)
        self.assertIn("user:b", ns["_WAITERS"])         # stamped before the task, still there
        pc = self.c_alone(ns, clock)
        clock.t += 1
        joined = ns["_matchmake"]("user:b")
        self.assertEqual(joined["pool_id"], pc["pool_id"])
        self.assertEqual(joined["target_autocast"], "fp32")

    def test_switch_off_with_a_refetch_during_training_was_already_safe(self):
        # The old code did clear the stamp when the member asked again while its pool trained.
        clock = _Clock()
        ns = _load(clock, reset_wait=False)
        self.first_task(ns, clock, refetch_while_training=True)
        pc = self.c_alone(ns, clock)
        clock.t += 1
        self.assertNotEqual(ns["_matchmake"]("user:b")["pool_id"], pc["pool_id"])

    def test_default_without_the_setting_is_on(self):
        clock = _Clock()
        ns = _load(clock, reset_wait=None)
        self.first_task(ns, clock)
        self.assertNotIn("user:b", ns["_WAITERS"])


class ActivationClearsStamps(unittest.TestCase):
    def pool(self, ns, clock):
        for c in ("user:a", "user:b"):
            ns["_mark_waiting"](c, ns["_hw_signature"](c))
        return {"pool_id": "p1", "clients": ["user:a", "user:b"], "status": "forming",
                "hardware_sig": ns["_hw_signature"]("user:a"), "created_at": clock.t, "deltas": {}}

    def test_successful_activation_clears_every_member(self):
        clock = _Clock()
        ns = _load(clock)
        self.assertTrue(ns["_activate_pool"](self.pool(ns, clock)))
        self.assertEqual(ns["_WAITERS"], {})

    def test_refused_activation_keeps_the_stamps(self):
        # Near the round end, or with no dataset yet, _activate_pool returns False and the
        # clients keep waiting: their wait is real and must keep counting.
        clock = _Clock()
        ns = _load(clock)
        ns["dataset_info"]["initialized"] = False
        self.assertFalse(ns["_activate_pool"](self.pool(ns, clock)))
        self.assertEqual(set(ns["_WAITERS"]), {"user:a", "user:b"})

    def test_switch_off_keeps_the_stamps(self):
        clock = _Clock()
        ns = _load(clock, reset_wait=False)
        self.assertTrue(ns["_activate_pool"](self.pool(ns, clock)))
        self.assertEqual(set(ns["_WAITERS"]), {"user:a", "user:b"})


if __name__ == "__main__":
    unittest.main()
