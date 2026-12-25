# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import datetime as dt, json, tempfile, unittest, zipfile
from pathlib import Path
import probe_cloud as p

def model(id, name="Phone", maker="Maker", versions=("34",), **more):
    return {"id": id, "name": name, "manufacturer": maker, "form": "PHYSICAL", "formFactor": "PHONE",
            "supportedAbis": ["arm64-v8a"], "supportedVersionIds": list(versions), **more}

def at(hour, minute=0): return dt.datetime(2026, 12, 25, hour, minute, tzinfo=p.PACIFIC)

class Rules(unittest.TestCase):
    def test_window_is_the_end_of_googles_day(self):
        self.assertFalse(p.in_window(at(9), p.SETTINGS))
        self.assertTrue(p.in_window(at(15, 30), p.SETTINGS))
        self.assertTrue(p.in_window(at(23, 30), p.SETTINGS))
        self.assertFalse(p.in_window(at(23, 45), p.SETTINGS), "a run may not reach into the next day")

    def test_window_on_the_day_the_clocks_change(self):
        now = dt.datetime(2026, 11, 1, 16, tzinfo=p.PACIFIC)
        self.assertTrue(p.in_window(now, p.SETTINGS))

    def test_minutes(self):
        def step(sec, nanos=0): return {"state": "complete", "testExecutionStep": {"testTiming": {"testProcessDuration": {"seconds": str(sec), "nanos": nanos}}}}
        self.assertEqual(1, p.billed(step(31), 5))
        self.assertEqual(2, p.billed(step(120), 5))
        self.assertEqual(3, p.billed(step(120, 5), 5))
        self.assertEqual(15, p.billed({"state": "inProgress"}, 15), "a running test counts in full")
        self.assertEqual(0, p.billed({"state": "complete", "outcome": {"summary": "inconclusive", "inconclusiveDetail": {"abortedByUser": True}}}, 5))
        self.assertEqual(5, p.billed({"state": "complete", "outcome": {"summary": "failure"}, "runDuration": {"seconds": "900"}}, 5))

    def test_queue(self):
        q = p.phones([model("a1", "A"), model("a1xx", "A"), model("b", "B", "Other"), model("old", "Old", versions=("28",)),
                      model("w", "Watch", formFactor="WEARABLE"), model("c", "C", versions=("33", "36"))])
        self.assertEqual(["c", "b", "a1", "a1xx"], [x["id"] for x in q])
        self.assertEqual("36", q[0]["version"])

    def test_failed_phones_wait_and_end(self):
        q = p.phones([model("a", "A"), model("b", "B")])
        def run(phone, state, day): return {"phone": phone, "state": state, "day": day}
        self.assertEqual("b", p.next_phone(q, [run("a", "done", "1")], 2, "2")["id"])
        self.assertEqual("b", p.next_phone(q, [run("a", "failed", "1")], 2, "2")["id"], "the new phone first")
        self.assertIsNone(p.next_phone(q, [run("a", "failed", "2"), run("b", "done", "1")], 2, "2"))
        self.assertIsNone(p.next_phone(q, [run("a", "failed", "1"), run("a", "failed", "2"), run("b", "done", "1")], 2, "3"))
        self.assertEqual("a", p.next_phone(q, [run("a", "busy", "1"), run("a", "busy", "2"), run("b", "done", "1")], 2, "3")["id"])

    def test_results(self):
        text = "WORKS camera 0/5 4080x3060\n  normal\n  full picture\n  frames 12, 29.9 fps, mode keys {}\n  pixels: 64 <90> 1023\n\nUNCONFIRMED camera 2 8160x6120\n  full size\n  too dark\n  frames 3, 7.5 fps, mode keys {a=1}\n"
        r = p.results_in(text)
        self.assertEqual([("WORKS", "0/5", "64 <90> 1023"), ("UNCONFIRMED", "2", "")], [(x["verdict"], x["camera"], x["pixels"]) for x in r])

class CloseCheck(unittest.TestCase):
    def test_answers_in_the_log(self):
        self.assertEqual(["ok", "HANG"], p.close_check("I CloudProbe: CLOSE lens=0 ok 96 ms\nI CloudProbe: CLOSE lens=1 HANG\nI CloudProbe: CLOSE all ok (0)"))

class FakeGoogle:
    """One phone; Google keeps working while this program is killed."""
    used, started, down = 0, 0, False
    def __init__(self, s): pass
    def minutes_today(self, now):
        if FakeGoogle.down: raise OSError("no answer")
        return FakeGoogle.used
    def matrix(self, id, post=""): return {"state": "FINISHED", "resultStorage": {"googleCloudStorage": {"gcsPath": "gs://b/x/"}}}
    def run(self, *a, **k):
        if "models" in a: return json.dumps([model("a", "A")])
        if a[:2] == ("storage", "ls"): return "gs://b/x/a/artifacts/P-1-logs.zip\n"
        if a[:2] == ("storage", "cp"):
            with zipfile.ZipFile(a[3], "w") as z: z.writestr("probe-results.txt", "WORKS camera 0 40x30\n  w\n  n\n  frames 1, 2.0 fps, mode keys {}\n")
            return ""
        FakeGoogle.started += 1
        if FakeGoogle.crash: raise KeyboardInterrupt   # killed right after Google got it
        return "matrix-abc1"

class Crash(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); p.HOME = Path(self.dir.name); p.Google = FakeGoogle
        FakeGoogle.used = FakeGoogle.started = 0; FakeGoogle.down = FakeGoogle.crash = False
    def tearDown(self): self.dir.cleanup()
    def runs(self): return p.read(p.HOME / "runs.json", [])

    def test_a_run_left_behind_is_fetched_and_not_started_again(self):
        p.write(p.HOME / "runs.json", [{"key": "k", "phone": "a", "version": "34", "name": "M A", "day": "1", "state": "started", "at": 0, "matrix": "matrix-abc1"}])
        p.work(once=True)
        self.assertEqual("done", self.runs()[0]["state"]); self.assertEqual(0, FakeGoogle.started)
        self.assertEqual(1, p.read(p.HOME / "db/index.json", [])[0]["works"])

    def test_killed_while_starting_a_phone(self):
        FakeGoogle.crash = True
        with self.assertRaises(KeyboardInterrupt): p.work(once=True)
        self.assertEqual("submitting", self.runs()[0]["state"])
        FakeGoogle.crash = False; p.work(once=True)
        self.assertEqual(1, FakeGoogle.started, "not twice on one day"); self.assertEqual("failed", self.runs()[0]["state"])

    def test_no_free_minutes_or_no_answer_starts_nothing(self):
        FakeGoogle.used = 21; p.work(once=True)
        FakeGoogle.down = True
        with self.assertRaises(OSError): p.work(once=True)
        self.assertEqual(0, FakeGoogle.started)
        FakeGoogle.down = False; FakeGoogle.used = 20; p.work(once=True)
        self.assertEqual(1, FakeGoogle.started)

    def test_a_pause_with_a_date_ends_by_itself(self):
        noon = lambda day: dt.datetime(2026, 12, day, 20, tzinfo=dt.timezone.utc)
        (p.HOME / "pause").write_text("until 2026-12-28: other tests\n")
        self.assertTrue(p.paused(noon(26))); self.assertTrue(p.paused(noon(27)))
        self.assertFalse(p.paused(noon(28))); self.assertFalse((p.HOME / "pause").exists())
        (p.HOME / "pause").write_text(""); self.assertTrue(p.paused(noon(28)))

if __name__ == "__main__": unittest.main()
