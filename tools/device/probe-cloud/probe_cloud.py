#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs RawLens Probe on every real phone of Google's Test Lab, a few a day, on free minutes only. See README.md."""
import datetime as dt, fcntl, json, math, os, re, shutil, subprocess, sys, time, urllib.parse, urllib.request, uuid, zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

HOME = Path(os.environ.get("PROBE_CLOUD_HOME", Path.home() / "RawLens-prior" / "probe-cloud"))
SETTINGS = {
    "project": "", "configuration": "default",   # yours, in settings.json: Firebase project and gcloud configuration
    "max_minutes_a_day": 25,        # of everybody's tests in the project; Google gives 30
    "probe_seconds": 220, "timeout_minutes": 5,
    "hours_before_reset": 9,        # start late, so tests made by hand get the free minutes first
    "minutes_kept_before_reset": 20, "longest_wait_minutes": 45, "tries": 2, "failures_until_pause": 3,
}
PACIFIC = ZoneInfo("America/Los_Angeles")   # Google counts days there


def write(path, data):
    """Whole or not at all: a crash while writing keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with open(part, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True); f.flush(); os.fsync(f.fileno())
    os.replace(part, path)


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def say(text):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    with open(HOME / "log.txt", "a") as f: f.write(line + "\n")


# ---- pure rules (test_probe_cloud.py)

def day_start(now):
    return now.astimezone(PACIFIC).replace(hour=0, minute=0, second=0, microsecond=0)


def in_window(now, s):
    end = (day_start(now) + dt.timedelta(days=1, hours=2)).replace(hour=0)
    left = (end - now).total_seconds() / 60
    return s["minutes_kept_before_reset"] + s["timeout_minutes"] <= left <= s["hours_before_reset"] * 60



def paused(now):
    """By the file `pause`. One that begins with "until 2026-12-28" ends by itself on that day, at Google's reset of the minutes."""
    f = HOME / "pause"
    if not f.exists(): return False
    until = re.match(r"until (\d{4}-\d\d-\d\d)", f.read_text())
    if not until or now.astimezone(PACIFIC).date() < dt.date.fromisoformat(until[1]): return True
    f.unlink(); say("the pause is over")
    return False

def billed(step, timeout_minutes):
    """Minutes Google may bill for one phone: begun minutes of test time; the whole limit while it is not known."""
    if step.get("state") != "complete": return timeout_minutes
    timing = step.get("testExecutionStep", {}).get("testTiming", {}).get("testProcessDuration")
    if timing: return max(1, math.ceil(int(timing.get("seconds", 0)) / 60 + (1e-9 if timing.get("nanos") else 0)))
    outcome = step.get("outcome", {})
    if outcome.get("inconclusiveDetail", {}).get("abortedByUser") or outcome.get("summary") == "skipped": return 0
    return min(timeout_minutes, math.ceil(int(step.get("runDuration", {}).get("seconds", 60)) / 60))


def phones(models):
    """Phones the probe can run on, one of each name first, then the regional twins; makers take turns."""
    found, names = [], set()
    for m in sorted(models, key=lambda m: (len(m["id"]), m["id"])):
        versions = [int(v) for v in m.get("supportedVersionIds", []) if v.isdigit() and int(v) >= 29]
        if m.get("form") != "PHYSICAL" or not versions or m.get("formFactor") in ("WEARABLE", "TV", "AUTOMOTIVE"): continue
        if "arm64-v8a" not in m.get("supportedAbis", []) and "armeabi-v7a" not in m.get("supportedAbis", []): continue
        name = f"{m['manufacturer']} {m['name']}".lower()
        found.append({"id": m["id"], "version": str(max(versions)), "maker": m["manufacturer"], "name": m["name"],
                      "twin": name in names, "phone": m.get("formFactor") == "PHONE"})
        names.add(name)
    turn = {}
    for p in sorted(found, key=lambda p: (-int(p["version"]), p["id"])):
        key = (p["twin"], not p["phone"], p["maker"].lower())
        p["turn"] = turn[key] = turn.get(key, -1) + 1
    return sorted(found, key=lambda p: (p["twin"], not p["phone"], p["turn"], p["maker"].lower()))


def next_phone(queue, runs, tries, today):
    """The first phone without a result; a phone that failed waits for another day, behind the ones never tried."""
    def of(p): return [r for r in runs if r["phone"] == p["id"] and r["state"] != "busy"]
    def rested(p): return not any(r["phone"] == p["id"] and r["day"] == today for r in runs)
    left = [p for p in queue if not any(r["state"] in ("done", "started", "submitting") for r in of(p)) and len(of(p)) < tries and rested(p)]
    return min(left, key=lambda p: len(of(p)), default=None)


# ---- Google

class Google:
    def __init__(self, s):
        self.s = s
        self.env = {**os.environ, "CLOUDSDK_ACTIVE_CONFIG_NAME": s["configuration"], "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
        self.exe = shutil.which("gcloud") or next((p for p in ("/opt/homebrew/bin/gcloud", "/usr/local/bin/gcloud",
            str(Path.home() / "google-cloud-sdk/bin/gcloud")) if Path(p).exists()), None)
        if not self.exe: raise RuntimeError("gcloud not found")
        self.token, self.token_at = None, 0

    def run(self, *args, timeout=600):
        r = subprocess.run([self.exe, *args], env=self.env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        if r.returncode: raise RuntimeError(f"gcloud {args[0]} {args[1]}: {r.stderr.strip()[-600:]}")
        return r.stdout

    def api(self, url, post=False):
        if time.time() - self.token_at > 1500:
            self.token, self.token_at = self.run("auth", "print-access-token").strip(), time.time()
        q = urllib.request.Request(url, data=b"" if post else None, method="POST" if post else "GET",
            headers={"Authorization": "Bearer " + self.token, "x-goog-user-project": self.s["project"]})
        with urllib.request.urlopen(q, timeout=60) as r: return json.load(r)

    def pages(self, url, field):
        page = ""
        while True:
            d = self.api(url + ("&" if "?" in url else "?") + "pageSize=100" + (f"&pageToken={urllib.parse.quote(page)}" if page else ""))
            yield from d.get(field, [])
            page = d.get("nextPageToken")
            if not page: return

    def matrix(self, id, post=""):
        return self.api(f"https://testing.googleapis.com/v1/projects/{self.s['project']}/testMatrices/{id}{post}", post=bool(post))

    def minutes_today(self, now):
        """From Google's own records, so tests of other sessions and of a day this Mac crashed count too."""
        base = f"https://toolresults.googleapis.com/toolresults/v1beta3/projects/{self.s['project']}/histories"
        since, total = day_start(now).timestamp(), 0
        for h in list(self.pages(base, "histories")):
            for e in self.pages(f"{base}/{h['historyId']}/executions", "executions"):
                if int(e["creationTime"]["seconds"]) < since: break   # newest first
                limit = 45
                if e.get("testExecutionMatrixId"):
                    limit = math.ceil(float(self.matrix(e["testExecutionMatrixId"])["testSpecification"].get("testTimeout", "2700s")[:-1]) / 60)
                total += sum(billed(x, limit) for x in self.pages(f"{base}/{h['historyId']}/executions/{e['executionId']}/steps", "steps"))
        return total


# ---- one phone

ENDED = {"FINISHED", "ERROR", "CANCELLED", "INVALID"}


def submit(g, s, runs, phone, today):
    run = {"key": uuid.uuid4().hex[:12], "phone": phone["id"], "version": phone["version"], "name": f"{phone['maker']} {phone['name']}",
           "day": today, "state": "submitting", "at": time.time()}
    runs.append(run); write(HOME / "runs.json", runs)     # on disk before Google hears of it
    out = g.run("firebase", "test", "android", "run", "--project", s["project"], "--type", "instrumentation", "--async", "--format=json",
        "--app", str(HOME / "apk/probe.apk"), "--test", str(HOME / "apk/probe-test.apk"), "--use-orchestrator",
        "--test-targets", "class com.matthew.rawlens.CloudProbeDeviceTest", "--environment-variables", f"probeSeconds={s['probe_seconds']}",
        "--device", f"model={phone['id']},version={phone['version']}", "--timeout", f"{s['timeout_minutes']}m",
        "--num-flaky-test-attempts=0", "--no-record-video", "--no-performance-metrics", "--no-auto-google-login",
        "--directories-to-pull", "/sdcard/Download/RawLens/probe", "--results-dir", f"probe-cloud/{run['key']}")
    run["matrix"] = re.search(r"matrix-[a-z0-9]+", out).group(0)
    run["state"] = "started"; write(HOME / "runs.json", runs)
    say(f"{run['name']} ({phone['id']} {phone['version']}): {run['matrix']}")
    return run


def follow(g, s, runs, run):
    """Until Google is done with it, also for a run an earlier start of this program left behind."""
    while True:
        m = g.matrix(run["matrix"])
        if m["state"] in ENDED: break
        if m["state"] in ("PENDING", "VALIDATING") and time.time() - run["at"] > s["longest_wait_minutes"] * 60:
            g.matrix(run["matrix"], ":cancel"); run["cancelled"] = True; write(HOME / "runs.json", runs)
        time.sleep(20)
    folder = HOME / "results" / f"{run['phone']}-{run['version']}-{run['key']}"
    folder.mkdir(parents=True, exist_ok=True)
    if not run.get("cancelled"):
        root = m["resultStorage"]["googleCloudStorage"]["gcsPath"].rstrip("/")
        names = g.run("storage", "ls", root + "/**").split()
        for n in names:
            if n.endswith((".zip", "-running.txt", "/logcat", ".xml")): g.run("storage", "cp", n, str(folder / n.rsplit("/", 1)[-1]))
    good = any(folder.glob("*-logs.zip"))
    run["state"] = "done" if good else "busy" if run.get("cancelled") else "failed"
    run["matrix_state"] = m["state"]; run["ended"] = time.time(); run["folder"] = folder.name
    write(HOME / "runs.json", runs)
    say(f"{run['name']}: {run['state']} ({m['state']}, {len(list(folder.iterdir()))} files)")


# ---- database

RESULT = re.compile(r"^(\w+) camera (\S+) (\S+)\n  (.*)\n  (.*)\n  frames (\d+), ([\d.]+) fps, mode keys (.*?)(?:\n  pixels: (.*))?$", re.M)


def results_in(text):
    return [dict(zip(("verdict", "camera", "size", "way", "note", "frames", "fps", "mode_keys", "pixels"), m)) for m in RESULT.findall(text)]


def close_check(log):
    """What each lens said when a session with RAW alone was closed: "ok" or "HANG"."""
    return re.findall(r"CloudProbe\s*: CLOSE lens=\S+ (ok|HANG)", log)


def database(runs):
    """One JSON per phone, and the lens profile ZIPs RawLens can import. Nothing here changes the app."""
    index = []
    for r in (r for r in runs if r["state"] == "done"):
        folder = HOME / "results" / r["folder"]
        lenses = []
        for z in sorted(folder.glob("*-logs.zip")):
            with zipfile.ZipFile(z) as f:
                for n in f.namelist():
                    if n.rsplit("/", 1)[-1] == "probe-results.txt" and "before-" not in n: lenses = results_in(f.read(n).decode("utf-8", "replace")) or lenses
        closing = [c for l in folder.glob("logcat*") for c in close_check(l.read_text("utf-8", "replace"))]
        entry = {"raw_alone_closes": None if not closing else "HANG" not in closing, "id": r["phone"], "name": r["name"], "android": r["version"], "day": r["day"], "lenses": lenses}
        write(HOME / "db" / f"{r['phone']}-{r['version']}.json", entry)
        profiles = sorted(folder.glob("*-lens-profile.zip"))
        if profiles: shutil.copyfile(profiles[-1], HOME / "db" / f"{r['phone']}-{r['version']}-lens-profile.zip")
        index.append({"id": r["phone"], "name": r["name"], "android": r["version"], "profile": bool(profiles), "raw_alone_closes": entry["raw_alone_closes"],
                      "works": sum(l["verdict"] == "WORKS" for l in lenses), "unconfirmed": sum(l["verdict"] == "UNCONFIRMED" for l in lenses)})
    write(HOME / "db" / "index.json", index)
    return index


# ---- the day

def work(once=False):
    s = {**SETTINGS, **read(HOME / "settings.json", {})}
    runs = read(HOME / "runs.json", [])
    g = None
    for r in runs:
        if r["state"] == "started":
            g = g or Google(s); follow(g, s, runs, r)
        elif r["state"] == "submitting": r["state"] = "failed"; write(HOME / "runs.json", runs)  # its minutes are in Google's records
    database(runs)
    while True:
        now = dt.datetime.now(dt.timezone.utc)
        if paused(now): return say("paused: " + (HOME / "pause").read_text().strip())
        # The very first phone runs at any hour: it shows early whether everything works.
        if not (once or not runs or in_window(now, s)): return
        g = g or Google(s)
        used = g.minutes_today(now)                      # raises when Google does not answer: then nothing is started
        if used + s["timeout_minutes"] > s["max_minutes_a_day"]: return say(f"{used} minutes used today, nothing more is started")
        queue = phones(json.loads(g.run("firebase", "test", "android", "models", "list", "--project", s["project"], "--format=json")))
        write(HOME / "queue.json", queue)
        phone = next_phone(queue, runs, s["tries"], str(day_start(now).date()))
        if not phone: return say("every phone has been tried")
        say(f"{used} minutes used today")
        follow(g, s, runs, submit(g, s, runs, phone, str(day_start(now).date())))
        database(runs)
        last = [r for r in runs if r["state"] != "busy"][-s["failures_until_pause"]:]
        if len(last) == s["failures_until_pause"] and all(r["state"] == "failed" for r in last):
            (HOME / "pause").write_text(f"{len(last)} phones failed in a row. Look at results/, then delete this file.")
        if once: return


def status():
    runs, queue = read(HOME / "runs.json", []), read(HOME / "queue.json", [])
    done = {r["phone"] for r in runs if r["state"] == "done"}
    print(f"{len(done)} of {len(queue) or '?'} phones done" + (", PAUSED" if (HOME / "pause").exists() else ""))
    for r in runs[-12:]: print(f"  {r['day']} {r['name']} ({r['phone']} {r['version']}): {r['state']}")


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "work"
    if what == "status": return status()
    lock = open(HOME / "lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: return print("already running")
    if what == "database": return print(len(database(read(HOME / "runs.json", []))), "phones")
    if what == "minutes": return print(Google({**SETTINGS, **read(HOME / "settings.json", {})}).minutes_today(dt.datetime.now(dt.timezone.utc)))
    try: work(once=what == "once")
    except Exception as e:
        say(f"stopped, the next start goes on: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__": main()
