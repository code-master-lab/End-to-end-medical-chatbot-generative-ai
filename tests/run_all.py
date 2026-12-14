# ╔══════════════════════════════════════════════════════════════════════╗
# ║  RUN ALL TESTS — one command, one summary table                      ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Runs the numbered test files one after another, each in its own fresh
#   Python process (so the fake services of one file can never disturb the
#   next), then prints a table of what passed.
#
# TWO GROUPS
#   FREE group   (default)  01 environment, 04 prompts+router, 05 storage,
#                           06 sliding window, 07 web API, 09 authentication (switch ON),
#                           10 the app with the login switch OFF.
#                           No AI/search cost. (05 also talks to MongoDB if
#                           MONGODB_URI is set; that is free.)
#   LIVE group   (--live)   02 model, 03 retrieval, 08 live conversation.
#                           These call Groq / Pinecone and use your quota.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/run_all.py                    free group only
#   python tests/run_all.py --live             free + live
#   python tests/run_all.py --live --pageindex also test PageIndex (slow)
#
# A file can also say SKIP (exit code 3): for example test_09 when the login files are not installed yet.
# SKIP is not a failure.
#
# Exit code is 0 only when nothing failed.
# ════════════════════════════════════════════════════════════════════════

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

FREE = ["test_01_environment.py", "test_04_prompts_and_router.py", "test_05_memory_store.py",
        "test_06_sliding_window.py", "test_07_api_endpoints.py", "test_09_auth.py", "test_10_auth_off.py"]
LIVE = ["test_02_model_groq.py", "test_03_retrieval_engines.py", "test_08_live_conversation.py"]


def main() -> int:
    include_live = "--live" in sys.argv
    files = sorted(FREE + (LIVE if include_live else []))
    results = []
    for name in files:
        extra = ["--with-pageindex"] if (name == "test_03_retrieval_engines.py" and "--pageindex" in sys.argv) else []
        started = time.perf_counter()
        code = subprocess.run([sys.executable, str(HERE / name), *extra], cwd=ROOT).returncode
        results.append((name, code, time.perf_counter() - started))

    print("\n" + "=" * 72 + "\nSUMMARY\n" + "=" * 72)
    for name, code, seconds in results:
        label = "PASS" if code == 0 else "SKIP" if code == 3 else "FAIL"
        print(f"  {label}  {name:34s} {seconds:6.1f}s")
    if not include_live:
        print("\n  (live tests skipped: add --live to also test Groq, Pinecone and the full conversation)")
    failed = [name for name, code, _ in results if code not in (0, 3)]
    print("\n" + ("ALL GOOD" if not failed else f"{len(failed)} file(s) failed: {', '.join(failed)}") + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
