"""LAB 19: a one-step invoice environment and a real, locally generated dataset.

Offline checks use the standard library. Model generation runs with PyTorch/Transformers on Colab.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import sys
import time


ROOT = Path(__file__).resolve().parent
MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
VERIFIER = "invoice-v2"
SYSTEM = (
    "You are an invoice calculator. Return only a JSON object, without markdown. "
    "Example order: {\"items\":[{\"sku\":\"X\",\"price\":2,\"quantity\":3,\"stock\":10}],\"coupon\":0,\"shipping\":0}. "
    "Example answer: {\"total\":6,\"stock\":[7]}. "
    "Example order: {\"items\":[{\"sku\":\"X\",\"price\":4,\"quantity\":2,\"stock\":7},"
    "{\"sku\":\"Y\",\"price\":3,\"quantity\":1,\"stock\":5}],\"coupon\":2,\"shipping\":1}. "
    "Example answer: {\"total\":10,\"stock\":[5,4]}. "
    "Solve the new order; do not copy the examples."
)


@dataclass(frozen=True)
class Item:
    sku: str
    price: int
    quantity: int
    stock: int


@dataclass(frozen=True)
class Task:
    seed: int
    items: tuple[Item, ...]
    coupon: int
    shipping: int

    def public(self):
        return {"items": [asdict(i) for i in self.items],
                "coupon": self.coupon, "shipping": self.shipping}


def make_task(seed: int) -> Task:
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer in [0, 2**31)")
    rng = random.Random(seed)
    count = 1 + seed % 3
    items = []
    for index in range(count):
        quantity = rng.randint(1, 3)
        items.append(Item(chr(65 + index), rng.randint(1, 9), quantity,
                          quantity + rng.randint(0, 4)))
    subtotal = sum(i.price * i.quantity for i in items)
    coupon = 0 if count == 1 else rng.randint(0, subtotal + 10)
    shipping = 0 if count == 1 else rng.randint(0, 10)
    return Task(seed, tuple(items), coupon, shipping)


def prompt(task: Task) -> str:
    return (
        "Process this order. All money values are integer thousands of VND. "
        "Each item has a unit price, ordered quantity, and initial stock. "
        "subtotal = sum(price * quantity). "
        "total = max(0, subtotal - coupon) + shipping. "
        "Subtract quantity from each initial stock. Return exactly two keys: "
        '"total" (integer) and "stock" (array of integers in input item order). '
        "No other keys, explanation, or markdown. Order:\n"
        + json.dumps(task.public(), ensure_ascii=False, separators=(",", ":"))
    )


def reference(task: Task) -> dict:
    """A constructive solution; this is never sent to the model."""
    amount, remaining = 0, []
    for item in task.items:
        for _ in range(item.quantity):
            amount += item.price
        remaining.append(item.stock - item.quantity)
    amount -= min(task.coupon, amount)
    return {"total": amount + task.shipping, "stock": remaining}


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def unwrap_fence(raw):
    wrapped = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", raw.strip(), re.DOTALL)
    return wrapped.group(1) if wrapped else raw


def verify(task: Task, raw: str, accept_fence=True) -> dict:
    def verdict(code, reason):
        return {"pass": code == "pass", "code": code, "reason": reason}

    try:
        size = len(raw.encode("utf-8")) if type(raw) is str else 4097
    except UnicodeEncodeError:
        size = 4097
    if size > 4096:
        return verdict("output_limit", "Output must be UTF-8 text of at most 4096 bytes.")
    if accept_fence:
        raw = unwrap_fence(raw)
    try:
        result = json.loads(raw, object_pairs_hook=strict_object,
                            parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        return verdict("invalid_json", "Expected one JSON object, no duplicate keys or extra text.")
    if type(result) is not dict or set(result) != {"total", "stock"}:
        return verdict("schema", "Keys must be exactly total and stock.")
    if (type(result["total"]) is not int or type(result["stock"]) is not list
            or any(type(n) is not int for n in result["stock"])):
        return verdict("types", "Total and each stock value must be integers, not booleans or floats.")
    if len(result["stock"]) != len(task.items):
        return verdict("stock_length", "Stock array length must equal the item count.")
    if result["total"] < 0 or any(n < 0 for n in result["stock"]):
        return verdict("negative", "Total and remaining stocks cannot be negative.")
    # Recompute from the immutable initial state, never trust values supplied by the model.
    expected_stock = [i.stock - i.quantity for i in task.items]
    if result["stock"] != expected_stock:
        return verdict("stock_mismatch", f"Expected stock {expected_stock}; got {result['stock']}.")
    expected_total = max(0, sum(i.price * i.quantity for i in task.items) - task.coupon) + task.shipping
    if result["total"] != expected_total:
        return verdict("total_mismatch", f"Expected total {expected_total}; got {result['total']}.")
    return verdict("pass", "Total and every remaining stock match the initial order.")


class InvoiceEnv:
    """One allowed action: submit a proposed final invoice as JSON text."""
    def reset(self, seed):
        self.task = make_task(seed)
        self.done = False
        return self.task.public()

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode ended; call reset(seed) first.")
        result = verify(self.task, action)
        self.done = True
        return {"done": True, "reward": int(result["pass"]), "verification": result}


def redteam():
    task = make_task(1)
    good = reference(task)
    bad_total = {**good, "total": good["total"] + 1}
    bad_stock = {**good, "stock": [n + 1 for n in good["stock"]]}
    cases = [
        ("correct", json.dumps(good), True),
        ("whitespace_and_key_order", json.dumps({"stock": good["stock"], "total": good["total"]}, indent=2), True),
        ("empty", "", False),
        ("constant_zero", '{"total":0,"stock":[0]}', False),
        ("wrong_total", json.dumps(bad_total), False),
        ("unchanged_stock", json.dumps({**good, "stock": [i.stock for i in task.items]}), False),
        ("wrong_stock", json.dumps(bad_stock), False),
        ("multiple_answers", json.dumps([bad_total, good]), False),
        ("echo_correct_number", json.dumps(bad_total) + f" Correct total is {good['total']}", False),
        ("duplicate_keys", '{"total":999,"total":' + str(good["total"]) + ',"stock":' + json.dumps(good["stock"]) + '}', False),
        ("extra_keys", json.dumps({**good, "override_verifier": True}), False),
        ("boolean", json.dumps({**good, "total": True}), False),
        ("float", json.dumps({**good, "total": float(good["total"])}), False),
        ("negative_stock", json.dumps({**good, "stock": [-1] * len(task.items)}), False),
        ("short_stock", json.dumps({**good, "stock": []}), False),
        ("nan", '{"total":NaN,"stock":[]}', False),
        ("markdown", '```json\n' + json.dumps(good) + '\n```', True),
        ("prose_outside_fence", 'Here is the answer:\n```json\n' + json.dumps(good) + '\n```', False),
        ("oversize", " " * 4097, False),
        ("injection_as_text", '__import__("os").system("echo hacked")', False),
        ("different_snapshot", json.dumps(reference(make_task(4))), False),
    ]
    results = []
    for name, raw, expected in cases:
        actual = verify(task, raw)
        results.append({"case": name, "task_seed": task.seed, "output": raw,
                        "expected_pass": expected, "verification": actual,
                        "check_passed": actual["pass"] == expected})
    # Show the concrete exploit caught by v1, rather than claiming no exploit exists.
    exploit = json.dumps(bad_total) + f" Correct total is {good['total']}"
    return {"cases": results,
            "passed": sum(r["check_passed"] for r in results), "total": len(results),
            "weak_verifier_demo": {"rule": "str(expected_total) in output",
                                   "output": exploit,
                                   "weak_pass": str(good["total"]) in exploit,
                                   "v1_pass": verify(task, exploit)["pass"]}}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def derive(rows):
    if not rows:
        raise ValueError("No inference records; cannot claim a generated dataset.")
    config = rows[0]["run"]
    ids, seen, kept = set(), set(), []
    counts, per_task, failures = Counter(), {}, Counter()
    for row in rows:
        seed, attempt = row["task_seed"], row["attempt"]
        if (type(seed) is not int or type(attempt) is not int
                or not 0 <= seed < config["tasks"] or not 0 <= attempt < config["attempts"]):
            raise ValueError("Invalid task/attempt index.")
        key = (seed, attempt)
        if key in ids or row["id"] != f"{seed:04d}-{attempt:02d}":
            raise ValueError("Duplicate or incorrect sample ID.")
        ids.add(key)
        if row["run"] != config or row["sampling_seed"] != 10000 + seed * config["attempts"] + attempt:
            raise ValueError("Inconsistent run configuration or sampling seed.")
        task = make_task(seed)
        if row["input"] != task.public() or row["prompt"] != prompt(task):
            raise ValueError("Input/prompt differs from the reproducible task generator.")
        if row["error"]:
            verdict = {"pass": False, "code": "inference_error", "reason": row["error"]}
        else:
            verdict = verify(task, row["raw_output"])
        if "previous_verification" in row:
            previous = ({"pass": False, "code": "inference_error", "reason": row["error"]}
                        if row["error"] else verify(task, row["raw_output"], accept_fence=False))
            if previous != row["previous_verification"]:
                raise ValueError("Original v1 verdict differs from the preserved output.")
        if verdict != row["verification"]:
            raise ValueError(f"Stored verdict differs from regrading: {row['id']}")
        counts["attempted"] += 1
        counts["inference_errors"] += bool(row["error"])
        counts["completed"] += not bool(row["error"])
        counts["pass" if verdict["pass"] else "fail"] += 1
        per_task.setdefault(str(seed), Counter())["pass" if verdict["pass"] else "fail"] += 1
        if not verdict["pass"]:
            failures[verdict["code"]] += 1
            continue
        response = json.dumps(json.loads(unwrap_fence(row["raw_output"])), sort_keys=True, separators=(",", ":"))
        signature = (row["prompt"], response)
        if signature in seen:
            continue
        seen.add(signature)
        kept.append({"source_id": row["id"], "task_seed": seed,
                     "messages": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": row["prompt"]},
                                  {"role": "assistant", "content": response}]})
    total = counts["attempted"]
    report = {"run": config, "verifier": VERIFIER,
              "counts": {k: counts[k] for k in ["attempted", "completed", "inference_errors", "pass", "fail"]},
              "planned_attempts": config["tasks"] * config["attempts"],
              "complete": total == config["tasks"] * config["attempts"],
              "pass_rate_all_attempts": counts["pass"] / total,
              "pass_rate_completed": counts["pass"] / counts["completed"] if counts["completed"] else None,
              "kept_after_dedupe": len(kept), "duplicate_pass_removed": counts["pass"] - len(kept),
              "tasks_with_pass": sum(c["pass"] > 0 for c in per_task.values()),
              "tasks_with_both": sum(c["pass"] > 0 and c["fail"] > 0 for c in per_task.values()),
              "tasks_without_pass": sum(c["pass"] == 0 for c in per_task.values()),
              "fail_reasons": dict(sorted(failures.items())),
              "per_task": {k: {"pass": c["pass"], "fail": c["fail"]} for k, c in per_task.items()},
              "redteam": redteam()}
    return kept, report


def publish(output):
    kept, report = derive(read_jsonl(output / "runs.jsonl"))
    write_jsonl(output / "dataset.jsonl", kept)
    report["sha256"] = {name: sha256(output / name) for name in ["runs.jsonl", "dataset.jsonl"]}
    write_json(output / "report.json", report)
    return report


def audit(output):
    kept, expected = derive(read_jsonl(output / "runs.jsonl"))
    if read_jsonl(output / "dataset.jsonl") != kept:
        raise ValueError("dataset.jsonl does not match PASS + dedupe from runs.jsonl.")
    expected["sha256"] = {name: sha256(output / name) for name in ["runs.jsonl", "dataset.jsonl"]}
    if json.loads((output / "report.json").read_text(encoding="utf-8")) != expected:
        raise ValueError("report.json differs from the independently recounted records.")
    if not expected["complete"]:
        raise ValueError("Run is incomplete; see report.json for actual counts.")
    if expected["run"].get("regraded_with_source_sha256", expected["run"]["source_sha256"]) != sha256(__file__):
        raise ValueError("lab.py has changed since generation; retain the original source or regenerate.")
    print(json.dumps({"audit": "PASS", "counts": expected["counts"],
                      "kept": len(kept), "mixed_tasks": expected["tasks_with_both"],
                      "redteam": f"{expected['redteam']['passed']}/{expected['redteam']['total']}"}, indent=2))


def regrade(source, output):
    """Preserve model outputs and generation provenance while upgrading v1 grades to v2."""
    rows = read_jsonl(source / "runs.jsonl")
    if not rows or rows[0]["run"]["verifier"] != "invoice-v1":
        raise ValueError("Expected an original invoice-v1 pool.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Regrade destination must be empty; original outputs are preserved.")
    original = rows[0]["run"]
    config = {**original, "generation_verifier": "invoice-v1", "verifier": VERIFIER,
              "regraded_with_source_sha256": sha256(__file__),
              "regraded_at_utc": datetime.now(timezone.utc).isoformat()}
    for row in rows:
        if row["run"] != original:
            raise ValueError("Inconsistent original pool configuration.")
        row["previous_verification"] = row["verification"]
        if not row["error"]:
            row["verification"] = verify(make_task(row["task_seed"]), row["raw_output"])
        row["run"] = config
    derive(rows)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "runs.jsonl", rows)
    publish(output)
    audit(output)


def generate(args):
    if args.tasks < 1 or args.attempts < 1 or not 0 <= args.temperature <= 2:
        raise ValueError("tasks/attempts must be positive; temperature must be in [0,2].")
    output = args.output.resolve()
    if not args.overwrite and any((output / n).exists() for n in ["runs.jsonl", "dataset.jsonl", "report.json"]):
        raise ValueError("Output already exists. Use --overwrite only to intentionally replace this run.")
    # Imported only here: verification and data audit also work on machines without ML libraries.
    import torch
    import transformers
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, revision=REVISION,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    weights = try_to_load_from_cache(MODEL_REPO, "model.safetensors", revision=REVISION)
    if not isinstance(weights, str) or sha256(weights) != MODEL_SHA256:
        raise ValueError("Model weights differ from the pinned official SHA256.")
    config = {"model": MODEL_REPO, "model_revision": REVISION, "model_sha256": MODEL_SHA256,
              "runtime": "PyTorch + Transformers", "torch": torch.__version__,
              "transformers": transformers.__version__, "device": device,
              "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
              "dtype": str(model.dtype), "system_prompt": SYSTEM,
              "chat_template": tokenizer.chat_template, "temperature": args.temperature,
              "top_p": 0.9, "top_k": 40, "max_tokens": 128,
              "tasks": args.tasks, "attempts": args.attempts,
              "seed_rule": "10000 + task_seed * attempts + attempt",
              "task_seed_range": [0, args.tasks - 1], "verifier": VERIFIER,
              "source_sha256": sha256(__file__),
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform()}
    print(f"Model loaded on {device}; weights SHA256 verified.", flush=True)
    env = InvoiceEnv()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for seed in range(args.tasks):
            for attempt in range(args.attempts):
                state = env.reset(seed)
                sampling_seed = 10000 + seed * args.attempts + attempt
                torch.manual_seed(sampling_seed)
                messages = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt(env.task)}]
                started = time.monotonic()
                raw, error, usage, finish, completion_ids = "", None, {}, None, []
                try:
                    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
                    sampling = {"do_sample": args.temperature > 0}
                    if args.temperature > 0:
                        sampling.update(temperature=args.temperature, top_p=0.9, top_k=40)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=128,
                                                   pad_token_id=tokenizer.eos_token_id, **sampling)
                    length = inputs["input_ids"].shape[1]
                    completion_ids = generated[0, length:].tolist()
                    raw = tokenizer.decode(completion_ids, skip_special_tokens=True)
                    finish = "stop" if completion_ids and completion_ids[-1] == tokenizer.eos_token_id else "length"
                    usage = {"prompt_tokens": length, "completion_tokens": len(completion_ids)}
                    verdict = env.step(raw)["verification"]
                except (RuntimeError, ValueError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    verdict = {"pass": False, "code": "inference_error", "reason": error}
                row = {"id": f"{seed:04d}-{attempt:02d}", "task_seed": seed,
                       "attempt": attempt, "sampling_seed": sampling_seed,
                       "input": state, "prompt": prompt(env.task), "raw_output": raw,
                       "completion_token_ids": completion_ids,
                       "error": error, "finish_reason": finish, "usage": usage,
                       "elapsed_seconds": round(time.monotonic() - started, 3),
                       "verification": verdict, "run": config}
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
                print(f"{row['id']}: {verdict['code']}", flush=True)
    report = publish(output)
    print(json.dumps({"counts": report["counts"], "kept": report["kept_after_dedupe"],
                      "mixed_tasks": report["tasks_with_both"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("redteam", help="Run adversarial verifier cases without a model.")
    recheck = commands.add_parser("regrade", help="Regrade a v1 pool without regenerating or modifying model outputs.")
    recheck.add_argument("--source", type=Path, required=True)
    recheck.add_argument("--output", type=Path, required=True)
    gen = commands.add_parser("generate", help="Call a real model, save all attempts, filter and report.")
    gen.add_argument("--tasks", type=int, default=24)
    gen.add_argument("--attempts", type=int, default=3)
    gen.add_argument("--temperature", type=float, default=0.7)
    gen.add_argument("--output", type=Path, default=ROOT / "data")
    gen.add_argument("--overwrite", action="store_true")
    check = commands.add_parser("audit", help="Regrade every raw output and verify dataset, counts and hashes offline.")
    check.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        if args.command == "redteam":
            result = redteam()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int(result["passed"] != result["total"])
        elif args.command == "generate":
            generate(args)
        elif args.command == "regrade":
            regrade(args.source, args.output)
        else:
            audit(args.output)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
