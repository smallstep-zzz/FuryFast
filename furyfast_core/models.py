"""FuryAwesome catalog: list, size check, verified download, package summary.
The download URL always comes from the catalog entry (never from the client) and the SHA-256 must match."""
import hashlib
import json
import shutil
import threading
import time
import urllib.request as ur
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

CATALOG_URL = "https://raw.githubusercontent.com/smallstep-zzz/furyawesome/main/catalog.json"
ROOT = Path.home() / ".cache" / "furyfast"
JOBS = {}          # sha -> dict(state, done, total, error)
MAX_JSON = 8 << 20
MAX_INNER = 256 << 20


def catalog(max_age=3600):
    f = ROOT / "catalog.json"
    if not f.exists() or time.time() - f.stat().st_mtime > max_age:
        ROOT.mkdir(parents=True, exist_ok=True)
        f.write_bytes(ur.urlopen(CATALOG_URL, timeout=20).read())
    out = []
    for m in json.loads(f.read_text())["models"]:
        r, mo = m["release"], m["model"]
        out.append(dict(sha=r["author_sha256"], name=mo["name"], category=mo.get("category", ""), precision=r["precision"], version=r["version"],
                        license=mo.get("source_license", ""), summary=mo.get("short_description", ""), url=r["artifact_url"],
                        downloaded=path(r["author_sha256"], r["artifact_url"]).exists()))
    return out


def path(sha, url):
    return ROOT / "models" / sha / url.rsplit("/", 1)[1]


def _entry(sha):
    e = next((m for m in catalog() if m["sha"] == sha), None)
    if not e or not e["url"].startswith("https://huggingface.co/"):
        raise KeyError("카탈로그에 없는 모델")
    return e


def size(sha):
    e = _entry(sha)
    r = ur.urlopen(ur.Request(e["url"], method="HEAD"), timeout=20)
    return int(r.headers.get("Content-Length") or r.headers.get("x-linked-size") or 0)


def start_download(sha):
    e, n = _entry(sha), size(sha)
    dest = path(sha, e["url"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < 2 * n:
        raise OSError("디스크 여유 부족")
    if JOBS.get(sha, {}).get("state") == "running":
        return JOBS[sha]
    JOBS[sha] = job = dict(state="running", done=0, total=n, error=None)

    def run():
        h, part = hashlib.sha256(), dest.with_suffix(".part")
        try:
            with ur.urlopen(e["url"], timeout=60) as r, open(part, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b); h.update(b); job["done"] += len(b)
            if h.hexdigest() != sha:
                raise ValueError("SHA-256 불일치: 파일을 폐기함")
            part.replace(dest); job["state"] = "done"
        except Exception as ex:
            part.unlink(missing_ok=True); job.update(state="error", error=str(ex))
    threading.Thread(target=run, daemon=True).start()
    return job


def _json(z, name):
    i = z.getinfo(name)
    if i.file_size > MAX_JSON:
        raise ValueError(f"{name} 너무 큼")
    return json.loads(z.read(name))


def inspect(sha):
    """Summary read from the archive in memory; nothing is extracted or executed."""
    e = _entry(sha)
    z = zipfile.ZipFile(path(sha, e["url"]))
    outer = _json(z, "manifest.json")
    names = [i.filename for i in z.infolist()]
    inner_name = next((n for n in names if n.endswith(".fxbx") and "/" not in n), None)
    inner = None
    if inner_name:
        i = z.getinfo(inner_name)
        if i.file_size <= MAX_INNER:
            iz = zipfile.ZipFile(BytesIO(z.read(inner_name)))
            im = _json(iz, "manifest.json")
            edf = {x.filename: x.file_size for x in iz.infolist()}
            ks = [dict(id=k[:8], bucket=json.dumps(v[0].get("bucket"), sort_keys=True), bytes=edf.get(v[0]["file"], 0)) for k, v in im.get("kernels", {}).items()]
            inner = dict(kernels=len(ks), buckets=Counter(k["bucket"] for k in ks).most_common(6), edf_bytes=sum(k["bytes"] for k in ks),
                         parallel=im.get("parallel_config"), compiler=im.get("versions"), kernel_list=sorted(ks, key=lambda k: -k["bytes"])[:200])
    return dict(name=e["name"], files=len(names), bytes=sum(i.file_size for i in z.infolist()), release=outer.get("release_version"),
                compat=outer.get("compatibility"), io=outer.get("io_contract", {}).get("inputs"), inner=inner,
                has_graph=False, note="이 패키지에는 컴파일된 EDF와 메타만 있고 연산 의존성·시간은 없습니다. 시간은 NPU에서 공식 trace로 측정해야 합니다.")
