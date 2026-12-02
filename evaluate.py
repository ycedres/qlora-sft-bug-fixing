import argparse, json, os, pathlib, shutil, sys

REPO = pathlib.Path(os.environ["DATASET_REPO"]).resolve()
sys.path.insert(0, str(REPO))
from validation import pytest_log, sandbox
from validation.verify import git_apply

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["validation", "test"], required=True)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--predictions", help="JSONL written by generate.py")
src.add_argument("--reference", action="store_true", help="score the reference fixes (harness check)")
ap.add_argument("--out", required=True, help="results directory")
a = ap.parse_args()

assert sandbox.sandbox_available(), "bwrap and prlimit are required"
manifest = {r["id"]: r for r in map(json.loads, open(REPO / "data/evaluation_manifest.jsonl"))
            if r["split"] == a.split}
if a.reference:
    preds = {i: (REPO / r["reference_fix_patch"]).read_text() for i, r in manifest.items()}
else:
    preds = {p["id"]: p["diff"] for p in map(json.loads, open(a.predictions))}
assert set(preds) == set(manifest), "prediction ids do not match the split"

out = pathlib.Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
results = []
for rid in sorted(manifest):
    m, diff = manifest[rid], preds[rid]
    ev = out / rid
    ev.mkdir(exist_ok=True)
    (ev / "model.patch").write_text(diff)
    touched = {l[6:].split("\t")[0].strip() for l in diff.splitlines() if l.startswith("+++ b/")}
    if not touched:
        status = "no_diff"
    elif touched != {m["source_file"]}:
        status = "wrong_file"          # also blocks edits to the hidden tests
    else:
        ws, home = sandbox.fresh_workspace(f"eval_{rid[-6:]}")
        try:
            ok, _ = git_apply(ws, REPO / m["bug_patch"], ev / "bug_apply.log")
            assert ok, f"{rid}: bug patch did not apply"
            shutil.copy(REPO / m["hidden_test_file"], ws / m["hidden_test_install_path"])
            ok, _ = git_apply(ws, ev / "model.patch", ev / "model_apply.log")
            if not ok:
                status = "patch_failed"
            else:
                ids = m["regression_tests"] + m["preservation_tests"]
                run = sandbox.run_nox(ws, home, ids, ev / "tests.log")
                passed = pytest_log.all_passed(pytest_log.parse(run["output"]), ids)
                status = "resolved" if passed and not run["timed_out"] else "tests_failed"
        finally:
            sandbox.destroy_workspace(ws, home)
    results.append({"id": rid, "status": status})
    print(rid, status, flush=True)

counts = {}
for r in results:
    counts[r["status"]] = counts.get(r["status"], 0) + 1
summary = {"split": a.split, "total": len(results), "resolved": counts.get("resolved", 0),
           "by_status": counts, "results": results}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"resolved {summary['resolved']}/{summary['total']}", counts)
