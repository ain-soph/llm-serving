"""llama-swap eviction never unloads an entry whose request is waiting on the model being loaded (2026-12-13).

Image entries that call another llama-swap model mid-request:
- every Qwen-Image entry (prompt_enhance=llm; qwen-image-2.1-turbo-pe by default) and both MiniMax-H3-Image entries
  (prompt_enhance=llm) call the resident chat model qwen4-35b-a3b;
- minimax-h3-image-pe (prompt_enhance=official, its default) calls minimax-h3-image-pe-expander.
llama-swap's capacity router unloads the set with the least summed evict_cost (then the fewest models, then the
lexicographically smallest id list) and waits for its in-flight requests. If that set holds the waiting image entry,
the image request waits for the chat model and the chat model waits for the image request: the rewrite's urlopen times
out after 600 s. Before 2026-12-13 these entries had evict_cost 0, so with the chat model unloaded and e.g. the
expander, a moss model or ace-music + audio-analysis loaded beside them, the cheapest way to load Qwen4 was to unload the
waiting image entry itself.

Fix: evict_cost 39 on every Qwen-Image entry and on minimax-h3-image (minimax-h3-image-pe stays 101):
- above 30, the most the cheap entries (evict_cost <= 10, at least 4000 MB each) can cost to free the image entry's
  11000 MB, so freeing room without the waiting image entry is always cheaper;
- below 50 (Qwen4 uncensored, Flash-Next), so one idle image entry still goes before a chat model;
- 2 x 39 + 2 x 10 = 98 < 100: beside Qwen4 (51000) two image entries (21000) leave room for at most two cost-10
  entries (>= 4000 MB each), so unloading all of them stays cheaper than unloading Qwen4 (45 tied at 100 and lost);
- not a multiple of 10, so no set with the waiting entry ties with one of cheap entries only.
Left open (no evict_cost can tell a waiting entry from an idle one of the same cost): two or more image entries loaded
and only one of them can stay beside Qwen4; a gpu-lock placeholder (evict_cost 1000000) in the way.

The router model is a line-by-line port of llama-swap v273 internal/router/capacity.go evictionFor (single pool gpu).
Run: .venv/bin/python -m unittest tests.test_lsw_eviction      (LSW_EXHAUSTIVE=1: every loaded multiset, ~15 min)
"""
import itertools
import os
import re
import unittest
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LSW = ROOT / "platform/llama-swap"
POOL = 82032                        # docs/models.md section 1 (bin/gpu-pool on this Mac)
RESIDENT = "qwen4-35b-a3b"
PE, EXPANDER = "minimax-h3-image-pe", "minimax-h3-image-pe-expander"
CALLER_CMDS = re.compile(r"\$\{(qwen-image-cmd|h3-image-cmd)\}|services/image/(qwen-image|h3-image-mlx)/server\.py")   # services whose prompt_enhance=llm calls the chat model


def lsw_entries():
    """{id: {"gpu", "cost", "cmd"}} for every entry with a numeric capacities.gpu (config.yaml + conf.d)."""
    out = {}
    for f in [LSW / "config.yaml", *sorted((LSW / "conf.d").glob("*.yaml"))]:
        for mid, e in ((yaml.safe_load(f.read_text()) or {}).get("models") or {}).items():
            gpu = (e.get("capacities") or {}).get("gpu")
            if isinstance(gpu, int):
                out[mid] = {"gpu": gpu, "cost": int(e.get("evict_cost") or 0), "cmd": str(e.get("cmd") or "")}
    return out


def eviction_for(models, pool, target, running):
    """llama-swap v273 capacitySwapper.evictionFor: least total evict_cost, then fewest models, then sorted ids.
    models: {id: (gpu, cost)}."""
    cand = sorted(set(running) - {target})
    usage = [models[c][0] for c in cand]
    need = models[target][0] + sum(usage) - pool
    if need <= 0:
        return []
    n = len(cand)
    suffix = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + usage[i]
    freed, selected = suffix[0], [True] * n          # greedy seed: evict all, keep the expensive ones that can stay
    for i in sorted(range(n), key=lambda i: (-models[cand[i]][1], i)):
        if freed - usage[i] >= need:
            freed -= usage[i]
            selected[i] = False
    best = [cand[i] for i in range(n) if selected[i]]
    st = {"best": best, "cost": sum(models[c][1] for c in best), "freed": 0}
    chosen = []

    def search(i, cost):
        if st["freed"] >= need:
            if cost < st["cost"] or cost == st["cost"] and (
                    len(chosen) < len(st["best"]) or len(chosen) == len(st["best"]) and chosen < st["best"]):
                st["best"], st["cost"] = list(chosen), cost
            return
        if i == n or cost > st["cost"] or cost == st["cost"] and len(chosen) >= len(st["best"]):
            return
        if st["freed"] + suffix[i] < need:
            return
        chosen.append(cand[i])
        st["freed"] += usage[i]
        search(i + 1, cost + models[cand[i]][1])
        st["freed"] -= usage[i]
        chosen.pop()
        search(i + 1, cost)
    search(0, 0)
    return st["best"]


class Setup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = lsw_entries()
        cls.models = {k: (v["gpu"], v["cost"]) for k, v in cls.entries.items()}
        cls.callers = sorted(k for k, v in cls.entries.items() if CALLER_CMDS.search(v["cmd"]))
        # what each caller waits on while its request is in flight
        cls.waits = [(c, RESIDENT) for c in cls.callers] + [(PE, EXPANDER)]
        # entries that can share the pool with others (not the gpu-lock placeholders, not the whole-pool entries)
        cls.loadable = sorted(k for k in cls.models if not k.startswith("gpu-reserve-"))

    def with_costs(self, costs):
        return {k: (g, costs.get(k, c)) for k, (g, c) in self.models.items()}

    def stalls(self, models, k_max, pairs=None):
        """(waiting, target, others, evicted, alternative) where loading `target` unloads `waiting`; alternative = the
        set the router picks when `waiting` cannot be unloaded."""
        out = []
        for w, t in pairs or self.waits:
            others = [x for x in self.loadable if x not in (w, t)]
            for k in range(k_max + 1):
                for o in itertools.combinations(others, k):
                    if sum(models[x][0] for x in o) + models[w][0] > POOL:
                        continue
                    ev = eviction_for(models, POOL, t, (w,) + o)
                    if w in ev:
                        out.append((w, t, o, ev, eviction_for(models, POOL - models[w][0], t, o)))
        return out


class RouterPortTests(Setup):
    def test_port_reproduces_the_logged_live_decisions(self):
        """llama-swap's own log lines (2026-12-13 12:57, logs/regress/20261213-125748-7397) with today's config."""
        self.assertEqual(eviction_for(self.models, POOL, EXPANDER, [RESIDENT, PE]), [RESIDENT])
        self.assertEqual(eviction_for(self.models, POOL, RESIDENT, [PE, EXPANDER]), [EXPANDER])

    def test_port_tie_breaks(self):
        m = {"a": (5, 0), "b": (5, 0), "c": (10, 0), "t": (10, 0)}
        self.assertEqual(eviction_for(m, 20, "t", ["a", "b", "c"]), ["c"])            # fewest models first
        m = {"a": (10, 0), "b": (10, 0), "t": (10, 0)}
        self.assertEqual(eviction_for(m, 20, "t", ["b", "a"]), ["a"])                 # then sorted ids
        m = {"a": (10, 5), "b": (10, 3), "c": (10, 3), "t": (20, 0)}
        self.assertEqual(eviction_for(m, 30, "t", ["a", "b", "c"]), ["b", "c"])       # least total cost


class CostBandTests(Setup):
    """The exact branch: the evict_cost of every chat-calling image entry against its neighbours' costs."""

    def test_callers_are_the_qwen_image_and_h3_entries(self):
        self.assertEqual(self.callers, ["minimax-h3-image", PE, "qwen-image-2.1", "qwen-image-2.1-turbo",
                                        "qwen-image-2.1-turbo-pe"])

    def test_caller_costs_more_than_cheap_entries_can_cost_to_free_its_room(self):
        cheap = sorted((g, c) for k, (g, c) in self.models.items()
                       if 0 < c <= 10 and k not in self.callers and not k.startswith("gpu-reserve-"))
        for w in self.callers:
            gpu, freed, worst = self.models[w][0], 0, 0
            for g, c in cheap:                    # the smallest cheap entries: the most of them needed
                if freed >= gpu:
                    break
                freed, worst = freed + g, worst + c
            self.assertGreater(self.models[w][1], worst, w)
            self.assertNotEqual(self.models[w][1] % 10, 0, w)

    def test_two_idle_callers_and_what_fits_beside_them_go_before_the_resident(self):
        cheap = sorted((g, c) for k, (g, c) in self.models.items()
                       if 0 < c <= 10 and k not in self.callers and not k.startswith("gpu-reserve-"))
        plain = [w for w in self.callers if w != PE]
        for a, b in itertools.combinations(plain, 2):
            room = POOL - self.models[RESIDENT][0] - self.models[a][0] - self.models[b][0]
            worst = 0
            for g, c in cheap:                    # as many cheap entries as fit beside them
                if g > room:
                    break
                room, worst = room - g, worst + c
            self.assertLess(self.models[a][1] + self.models[b][1] + worst, self.models[RESIDENT][1], (a, b))

    def test_idle_caller_goes_before_a_chat_model(self):
        chats = [k for k in (RESIDENT, "qwen4-35b-a3b-uncensored", "qwen3.8-flash-next", "qwen3.8-flash-next-uncensored")
                 if k in self.models]
        for w in self.callers:
            if w == PE:   # must exceed the resident: the expander does not fit beside Qwen4 + PE (tests/test_image_prompt_enhance)
                self.assertGreater(self.models[w][1], self.models[RESIDENT][1])
                continue
            for chat in chats:
                self.assertLess(self.models[w][1], self.models[chat][1], (w, chat))


class StallScenarioTests(Setup):
    def test_formerly_stalling_cases(self):
        """Qwen4 not loaded; an image request with prompt_enhance=llm needs it back. Formerly the router unloaded the
        image entry itself (it frees enough alone at cost 0)."""
        for w in self.callers:
            for others in ([EXPANDER], ["moss-audio-8b-instruct"], ["ace-music-v1-flash", "audio-analysis"],
                           ["mammoth-1"], ["fireredasr2-aed-lid", "whisper-large-v3", "parakeet-ultra"]):
                if w in others or sum(self.models[x][0] for x in [w, *others]) > POOL:
                    continue
                ev = eviction_for(self.models, POOL, RESIDENT, [w, *others])
                self.assertTrue(ev, (w, others))
                self.assertNotIn(w, ev, (w, others))
        # the live reproduction: plain H3 in llm mode beside the expander -> the expander goes
        self.assertEqual(eviction_for(self.models, POOL, RESIDENT, ["minimax-h3-image", EXPANDER]), [EXPANDER])

    def test_old_costs_stall(self):
        """The same cases with the pre-2026-12-13 costs (0) stall: the scenario test can see the bug."""
        old = self.with_costs({w: 0 for w in self.callers if w != PE})
        self.assertEqual(eviction_for(old, POOL, RESIDENT, ["minimax-h3-image", EXPANDER]), ["minimax-h3-image"])
        self.assertTrue(self.stalls(old, 1))

    def test_no_avoidable_stall_with_up_to_three_other_entries(self):
        """Every waiting entry x every set of up to 3 other loaded entries that fits: the router never unloads the
        waiting entry unless the only alternative is unloading another chat-calling image entry (left open)."""
        bad = self.stalls(self.models, 3)
        avoidable = [s for s in bad if not any(x in self.callers for x in s[4])]
        self.assertEqual((len(avoidable), avoidable[:3]), (0, []))
        for w, t, o, ev, alt in bad:      # what is left needs a second image entry loaded
            self.assertTrue(any(x in self.callers for x in o), (w, o))

    @unittest.skipUnless(os.environ.get("LSW_EXHAUSTIVE"), "set LSW_EXHAUSTIVE=1 (every loaded multiset, ~15 min)")
    def test_no_avoidable_stall_any_loaded_set(self):
        """Entries with the same (gpu, evict_cost) are interchangeable to the router except for id ties, which cannot
        involve the waiting entry (its cost is not a multiple of 10): enumerate multisets of those classes."""
        for w, t in self.waits:
            classes = defaultdict(list)
            for x in self.loadable:
                if x not in (w, t):
                    classes[self.models[x]].append(x)
            classes = sorted(classes.items())

            def sets(i, room):
                if i == len(classes):
                    yield ()
                    return
                (g, _), members = classes[i]
                for k in range(len(members) + 1):
                    if k * g > room:
                        break
                    for rest in sets(i + 1, room - k * g):
                        yield tuple(members[:k]) + rest
            for o in sets(0, POOL - self.models[w][0]):
                ev = eviction_for(self.models, POOL, t, (w,) + o)
                if w in ev:
                    alt = eviction_for(self.models, POOL - self.models[w][0], t, o)
                    self.assertTrue(any(x in self.callers for x in alt), (w, t, o, ev, alt))


class ResidentTests(Setup):
    def test_resident_is_not_unloaded_where_it_was_kept_before(self):
        """Qwen4 loaded with up to 3 other entries, any other entry requested: the new costs never unload Qwen4
        where the pre-2026-12-13 costs kept it (an idle image entry still goes first)."""
        old = self.with_costs({w: 0 for w in self.callers if w != PE})
        others = [x for x in self.loadable if x != RESIDENT]
        worse = []
        for k in range(4):
            for o in itertools.combinations(others, k):
                if sum(self.models[x][0] for x in o) + self.models[RESIDENT][0] > POOL:
                    continue
                for t in others:
                    if t in o:
                        continue
                    if RESIDENT in eviction_for(self.models, POOL, t, (RESIDENT,) + o) and \
                            RESIDENT not in eviction_for(old, POOL, t, (RESIDENT,) + o):
                        worse.append((t, o))
        self.assertEqual((len(worse), worse[:3]), (0, []))

    def test_idle_image_entry_goes_before_the_resident(self):
        for w in self.callers:
            if w != PE:
                self.assertEqual(eviction_for(self.models, POOL, "moss-audio-8b-instruct", [RESIDENT, w]), [w])


if __name__ == "__main__":
    unittest.main()
