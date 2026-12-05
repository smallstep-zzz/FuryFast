"""furiosa-opt adapter: capture compile diagnostics, schedule and vISA through FuryNo5's `tplmachine capture`,
which wraps `cargo furiosa-opt compile`. Vendor JSON/vISA are stored raw, never guessed-at; only the log text is matched to known rules."""
import shutil
import subprocess
import sys
from pathlib import Path

from .risks import match_log


def available():
    return shutil.which("cargo-furiosa-opt") is not None


def capture(project, kernel, out_dir, allow_build_scripts=False):
    """Runs only for a project the caller trusts: Cargo build.rs/proc macros execute host code."""
    if not allow_build_scripts:
        return dict(ok=False, error="allow_build_scripts=True 필요: cargo build.rs·proc macro가 호스트 코드를 실행함")
    if not available():
        return dict(ok=False, error="cargo-furiosa-opt가 설치되어 있지 않음 (자동 설치하지 않음)")
    out = Path(out_dir)
    p = subprocess.run([sys.executable, "-m", "tplmachine", "capture", "--project", str(project), "--kernel", kernel,
                        "--out-dir", str(out), "--allow-build-scripts"], capture_output=True, text=True, timeout=1800)
    log = p.stdout + p.stderr
    return dict(ok=p.returncode == 0, returncode=p.returncode, out_dir=str(out), log_tail=log[-4000:],
                known_failures=[dict(rule=r["id"], title=r["title"], fix=r["fix"]) for r in match_log(log)])
