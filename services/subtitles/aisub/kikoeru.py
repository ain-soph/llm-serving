"""kikoeru-express (0.6.x) AI-lyric task API client. Routes live under /api/lyric/translate (routes/index.js mounts
translate.js at /lyric); every /api route except /api/auth/me and /api/health needs a JWT (Bearer)."""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

PENDING, TRANSCRIBING, SUCCESS, ERROR = 1, 2, 3, 4


class KikoeruError(Exception):
    def __init__(self, code, msg):
        super().__init__(f"HTTP {code}: {msg}")
        self.code = code


def id_to_code(work_id: int) -> str:
    """kikoeru idNumberToCode: type * 1e12 + digits; 8 digits from 1,000,000 up, else 6."""
    t, d = divmod(int(work_id), 10 ** 12)
    prefix = ["RJ", "BJ", "VJ", "CC"][t]
    return prefix + (f"{d:08d}" if d >= 1000000 else f"{d:06d}")


def code_to_id(code: str) -> int:
    code = code.upper()
    return ["RJ", "BJ", "VJ", "CC"].index(code[:2]) * 10 ** 12 + int(code[2:])


class Client:
    def __init__(self, base_url, user=None, password=None, timeout=120, log=print):
        self.base = base_url.rstrip("/")
        self.user, self.password = user, password
        self.timeout = timeout
        self.token = None
        self.log = log

    # ------------------------------------------------------------------ transport
    def _req(self, method, path, body=None, query=None, auth=True, sink=None, retry_auth=True):
        """JSON answer; with sink=callable(response), the callable reads the body (inside the open connection)."""
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        hdr = {}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode()
            hdr["Content-Type"] = "application/json"
        if auth:
            if not self.token:
                self.login()
            hdr["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, data=data, headers=hdr, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return sink(r) if sink else _json(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code == 401 and auth and retry_auth:
                self.token = None
                return self._req(method, path, body, query, auth, sink, retry_auth=False)
            try:
                msg = json.loads(msg).get("error", msg)
            except Exception:
                pass
            raise KikoeruError(e.code, msg)

    def login(self):
        if not self.user:
            raise KikoeruError(401, "no kikoeru credentials configured")
        r = self._req("POST", "/api/auth/me", {"name": self.user, "password": self.password}, auth=False)
        self.token = r["token"]

    def health(self):
        with urllib.request.urlopen(self.base + "/api/health", timeout=self.timeout) as r:
            return r.read().decode()

    # ------------------------------------------------------------------ worker side
    def acquire(self, worker_name):
        """-> {id, secret, audio_ext} or None when the queue is empty (404)."""
        try:
            return self._req("POST", "/api/lyric/translate/acquire", {"worker_name": worker_name})
        except KikoeruError as e:
            if e.code == 404:
                return None
            raise

    def task(self, task_id, secret):
        return self._req("GET", "/api/lyric/translate/get", query={"id": task_id, "secret": secret}).get("task")

    def status(self, task_id, secret, text):
        return self._req("POST", "/api/lyric/translate/status",
                         {"id": str(task_id), "secret": secret, "worker_status": text[:250]}).get("success")

    def download(self, task_id, secret, dst):
        tmp = dst + ".part"

        def save(r):
            n = 0
            with open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
            return n
        n = self._req("GET", "/api/lyric/translate/download", query={"id": task_id, "secret": secret}, sink=save)
        if not n:
            raise KikoeruError(502, "empty audio download")
        os.replace(tmp, dst)
        return dst

    def finish(self, task_id, secret, success, lrc=""):
        return self._req("POST", "/api/lyric/translate/finish",
                         {"id": int(task_id), "secret": secret, "success": bool(success), "lrc_content": lrc})

    def redo(self, task_id):
        """Back to PENDING (clears worker and secret)."""
        return self._req("POST", f"/api/lyric/translate/redo/{int(task_id)}", {})

    # ------------------------------------------------------------------ user side (import)
    def tasks(self, work_id=0, status=(PENDING, TRANSCRIBING, SUCCESS, ERROR)):
        """All tasks of a work (page=-1 returns every task when work_id > 0) or, without work_id, page by page."""
        if work_id:
            return self._req("GET", "/api/lyric/translate",
                             query={"page": -1, "work_id": work_id, "status": json.dumps(list(status))})["tasks"]
        out, page = [], 1
        while True:
            r = self._req("GET", "/api/lyric/translate", query={"page": page, "status": json.dumps(list(status))})
            out += r["tasks"]
            if not r["tasks"] or len(out) >= r["pagination"]["totalCount"]:
                return out
            page += 1

    def create(self, work_id, index):
        """PUT /translate/:work/:index. kikoeru refuses a second task for the same (work, audio path)."""
        return self._req("PUT", f"/api/lyric/translate/{int(work_id)}/{int(index)}", {})

    def tracks(self, work_id):
        """Flat list of audio tracks: {path (relative to the work dir), seq}."""
        tree = self._req("GET", f"/api/tracks/{int(work_id)}")
        out = []

        def walk(items, parent):
            for it in items:
                if it.get("type") == "folder":
                    walk(it.get("children", []), it.get("relPath") or "/".join(filter(None, [parent, it["title"]])))
                elif it.get("type") == "audio":
                    seq = str(it.get("hash", "")).split("/")[-1]
                    # = the audio_path kikoeru stores for a task: posix.join(track.subtitle || '', track.title)
                    out.append({"path": "/".join(filter(None, [it.get("subtitle") or parent, it["title"]])),
                                "seq": int(seq)})
        walk(tree, "")
        return out


def _json(b):
    try:
        return json.loads(b.decode("utf-8")) if b else {}
    except ValueError:
        return {"raw": b.decode("utf-8", "replace")}


# ---------------------------------------------------------------------------------- work folder lookup (on disk)
RJ = re.compile(r"(RJ|BJ|VJ)(\d{6,8})", re.I)


class WorkDirIndex:
    """RJ code -> work folders under the dlsite root (relative paths). kikoeru's API does not expose a work's
    folder, so the worker finds it on the shared disk to name its outputs; rebuilt at most every `min_age` s."""

    def __init__(self, root, cache_path, skip=("_asr",), max_depth=6, min_age=600, log=print):
        self.root, self.cache_path, self.skip, self.max_depth, self.min_age = root, cache_path, skip, max_depth, min_age
        self.log = log
        self.map, self.built = {}, 0.0
        if cache_path and os.path.exists(cache_path):
            try:
                d = json.load(open(cache_path, encoding="utf-8"))
                self.map, self.built = d["map"], d["built"]
            except Exception:
                pass

    def rebuild(self):
        t0 = time.time()
        m = {}

        def walk(d, rel, depth):
            try:
                it = list(os.scandir(d))
            except OSError:
                return
            for e in it:
                if not e.is_dir(follow_symlinks=False) or e.name.startswith(".") or (depth == 0 and e.name in self.skip):
                    continue
                r = f"{rel}/{e.name}" if rel else e.name
                hit = RJ.search(e.name)
                if hit:
                    code = hit.group(1).upper() + hit.group(2)
                    m.setdefault(code, []).append(unicodedata.normalize("NFC", r))
                if depth < self.max_depth:
                    walk(e.path, r, depth + 1)
        walk(self.root, "", 0)
        self.map, self.built = m, time.time()
        if self.cache_path:
            tmp = self.cache_path + ".tmp"
            json.dump({"map": m, "built": self.built}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.cache_path)
        self.log(f"work folder index: {len(m)} codes in {time.time() - t0:.0f} s")

    def find(self, code, audio_path):
        """Relative work folder whose <folder>/<audio_path> exists (the deepest such folder), or None."""
        for attempt in (0, 1):
            cands = [d for d in self.map.get(code.upper(), [])
                     if os.path.exists(os.path.join(self.root, d, audio_path))]
            if cands:
                return max(cands, key=len)
            if attempt == 0 and time.time() - self.built > self.min_age:
                self.rebuild()
            else:
                break
        return None
