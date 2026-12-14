"""Collect two GSM8K turns or replay saved calls. No network without --collect."""
import argparse
from decimal import Decimal
import getpass
import hashlib
import json
from pathlib import Path
import urllib.request as http

from arithmetic import evaluate
from verify import ROOT, samples, summarize

SETTINGS = json.loads((ROOT / "settings.json").read_text(encoding="utf8"))


class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def completion(key, messages):
    payload = dict(SETTINGS["config"], messages=messages)
    req = http.Request("https://api.deepseek.com/chat/completions",
                       data=json.dumps(payload).encode(),
                       headers={"Authorization": "Bearer " + key,
                                "Content-Type": "application/json"})
    with http.build_opener(NoRedirect()).open(req, timeout=45) as response:
        data = json.load(response)
    return dict(raw=data["choices"][0]["message"]["content"],
                tokens=data["usage"]["total_tokens"], model=data["model"])


def collect(data, path, ask):
    saved = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            k = row["id"], row["stage"]
            if k in saved or row["model"] != SETTINGS["config"]["model"]:
                raise ValueError("Duplicate or incompatible saved response")
            saved[k] = row["raw"]
    with path.open("a", encoding="utf8") as out:
        for batch in samples():
            for i in batch:
                prompt = SETTINGS["task"] + data[i]["question"]
                messages = [dict(role="user", content=prompt)]
                for stage in ("first", "review"):
                    if (i, stage) not in saved:
                        result = ask(messages.copy())
                        if result["model"] != SETTINGS["config"]["model"]:
                            raise ValueError("Model mismatch")
                        row = dict(id=i, stage=stage, **result)
                        print(json.dumps(row), file=out, flush=True)
                        saved[i, stage] = row["raw"]
                    if stage == "first":
                        messages.extend([dict(role="assistant", content=saved[i, stage]),
                                         dict(role="user", content=SETTINGS["review"])])


def compact(batch, i, gold, raw):
    try:
        obj = json.loads(raw)
        answer = Decimal(str(obj["answer"]).replace(",", "").strip())
        if not answer.is_finite():
            raise ValueError("Nonfinite answer")
        answer = str(answer)
        eq = obj.get("equation")
        if evaluate(eq) is None:
            eq = None
    except (ValueError, TypeError, KeyError, ArithmeticError):
        eq = answer = None
    return dict(batch=batch, id=i, gold=gold, answer=answer, equation=eq,
                digest=hashlib.sha256(raw.encode()).hexdigest())


def replay(data, paths):
    reviews = {}
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["stage"] != "review":
                continue
            if row["id"] in reviews or row["model"] != SETTINGS["config"]["model"]:
                raise ValueError("Duplicate or incompatible review")
            reviews[row["id"]] = row["raw"]
    ids = [(b, i) for b, group in zip("AB", samples()) for i in group]
    if set(reviews) != {i for b, i in ids}:
        raise ValueError("Expected the 400 planned GSM8K reviews")
    return [compact(b, i, data[i]["answer"].split("####")[-1].strip(), reviews[i])
            for b, i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, help="New JSONL file, never overwritten")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=Path, help="Paid run, append to local call log")
    mode.add_argument("--replay", type=Path, nargs="+", help="Offline call logs")
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SETTINGS["source_sha256"]:
        parser.error("GSM8K test.jsonl hash mismatch")
    data = list(map(json.loads, raw.splitlines()))
    if args.output.exists() or (args.collect and args.collect.resolve() == args.output.resolve()):
        parser.error("Choose a fresh output path separate from call logs")
    if args.collect:
        key = getpass.getpass("DeepSeek API key: ").strip()
        if not key:
            parser.error("API key required")
        collect(data, args.collect, lambda msgs: completion(key, msgs))
    rows = replay(data, args.replay or [args.collect])
    with args.output.open("xb") as out:
        for row in rows:
            out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    summarize(rows)


if __name__ == "__main__":
    main()
