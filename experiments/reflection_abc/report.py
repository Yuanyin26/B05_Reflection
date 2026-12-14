"""Offline comparison and local trace browser. Run audit.py on each attempt first."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from html import escape
import json
from math import comb
from pathlib import Path
from statistics import mean

from audit import ARMS, EPS, require
from run import read, sha

LABELS = {"public": "公开小矩阵", "large": "公开大矩阵", "stress": "既有压力集", "extra": "新增联合改派",
          "example": "指派示例", "expression": "表达式", "beacon": "信标离线复盘", "window": "大矩阵补测"}
TITLES = {"initial": "首测", "retry": "补跑", "window": "24 行补测", "compact": "16 行补测", "smoke": "连通测试"}


def paired(rows, arm, other, key="f"):
    differences = [x[arm][key] - x[other][key] for x in rows]
    w = sum(v > EPS for v in differences)
    l = sum(v < -EPS for v in differences)
    p = min(1., 2 * sum(comb(w+l, i) for i in range(min(w, l)+1)) / 2**(w+l))
    return {"wins": w, "ties": len(rows)-w-l, "losses": l, "sign_p": p}


def summarize(rows):
    """Never pool objective magnitudes across domains."""
    res = {"n": len(rows), "equal_k": [r["k"] for r in rows]}
    for arm in ARMS:
        res[arm] = {"improved": sum(r[arm]["f"] > r["f0"]+EPS for r in rows),
                    "matched_improved": sum(r[arm]["matched_best"] > r["f0"]+EPS for r in rows),
                    "missed_better": sum(r[arm]["best_seen"] > r[arm]["f"]+EPS for r in rows)}
        for key in ("calls", "tools", "new", "wall", "known_tokens", "unknown", "tool_errors", "protocol_errors"):
            res[arm][key] = sum(r[arm][key] for r in rows)
        if rows and all(r["upper"] for r in rows):
            res[arm]["mean_pp"] = 100 * mean(r[arm]["score"] - r["score0"] for r in rows)
            res[arm]["first_trial_pp"] = 100 * mean(
                (max(r[arm]["values"][:2])-r["f0"])/r["upper"] for r in rows)
            res[arm]["mean_score"] = mean(r[arm]["score"] for r in rows)
            res["mean_baseline"] = mean(r["score0"] for r in rows)
        if rows and all(r["optimum"] is not None and r["optimum"]-r["f0"] > EPS for r in rows):
            res[arm]["recovered"] = mean((r[arm]["f"]-r["f0"])/(r["optimum"]-r["f0"]) for r in rows)
    for a, b in ("CA", "CB", "BA"):
        res[a+b] = paired(rows, a, b)
        res["matched_"+a+b] = paired(rows, a, b, "matched_best")
    return res


def usage(calls):
    counter = Counter()
    for call in calls:
        counter["calls"] += 1
        data = call.get("usage", {})
        if data.get("total_tokens") is None:
            counter["unknown"] += 1
            continue
        require(data["prompt_tokens"]+data["completion_tokens"] == data["total_tokens"], "Token mismatch")
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            counter[key] += data[key]
    return counter


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def trace(folder, row, arm):
    path = folder / "runs" / row["id"] / (arm+".json.gz")
    raw = path.read_bytes()
    require(sha(raw) == row[arm]["trace_sha256"], "Regenerate audit before export")
    return json.loads(gzip.decompress(raw))


def metadata(root, merged):
    """Copies of first-pass results are references, never new billable requests."""
    first = read(root / "audit.json")
    chosen = read(merged / "audit.json")
    require(read(root / "plan.json") == read(merged / "plan.json"), "Unmatched main experiment")
    old = {r["id"]: r for r in first}
    require(list(old) == [r["id"] for r in chosen], "Changed case set")
    changed = set()
    for row in chosen:
        for arm in ARMS:
            prev = old[row["id"]][arm]
            if prev["trace_sha256"] != row[arm]["trace_sha256"]:
                require(prev["status"] != "succeeded", "Successful arm was replaced")
                changed.add((row["id"], arm))
    batches = {"initial": (root, first), "retry": (merged, chosen)}
    main_plan = read(root / "plan.json")
    for tag in ("window", "compact"):
        folder = root / tag
        if (folder / "plan.json").exists():
            plan = read(folder / "plan.json")
            require([c for c in main_plan["cases"] if c["huge"]] == plan["cases"], "Projection inputs differ")
            require(all(plan[k] == v for k, v in main_plan.items() if k != "cases"), "Changed settings")
            batches[tag] = (folder, read(folder / "audit.json"))
    return batches, changed


def collect(root, merged):
    batches, changed = metadata(root, merged)
    chosen = batches["retry"][1]
    main_by_id = {r['id']: r for r in chosen}
    counters = defaultdict(Counter)
    ledger, trials, groups = [], [], defaultdict(list)
    for batch, (folder, data) in batches.items():
        for r in data:
            for a in ARMS:
                record = trace(folder, r, a)
                retried = (r["id"], a) in changed
                if batch == "retry" and not retried:
                    continue
                selected = batch == "retry" or (batch == "initial" and not retried)
                paired_row = main_by_id[r["id"]] if selected else r
                calls = record["model_calls"]
                acc = usage(calls)
                counters[batch].update(acc)
                counters[batch].update({"arms": 1, "success": int(record["status"] == "succeeded")})
                groups[r["id"]].append((batch, record, selected))
                for i, c in enumerate(calls, 1):
                    payload = json.loads(c["messages"][-1]["content"])
                    lengths = {k+"_chars": len(json.dumps(payload[k], ensure_ascii=False)) if k in payload else 0
                               for k in ("working_memory", "task", "tools", "response_schema")}
                    ledger.append({"batch": batch, "id": r["id"], "arm": a, "main": selected,
                                   "call": i, "round": c["round"], "stage": c["stage"], "status": c["status"],
                                   "seconds": c.get("elapsed_seconds"),
                                   "input_chars": sum(len(m["content"]) for m in c["messages"]),
                                   **lengths, **c.get("usage", {})})
                trials.append({"batch": batch, "id": r["id"], "arm": a, "main": selected,
                               "group": r["group"], "F0": r["f0"], "U": r["upper"], "optimum": r["optimum"],
                               "min_edits": r["min_edits"], "score0": r["score0"], "holdout0": r["holdout0"],
                               "delta": r[a]["f"] - r["f0"], "delta_score": r[a]["score"]-r["score0"],
                               "search": (r["search_control"] or {}).get("f"),
                               "k": paired_row["k"],
                               **{k: v for k, v in r[a].items() if k not in ("values", "tool_types", "matched_best")},
                               "matched_best": paired_row[a]["matched_best"],
                               "prompt": acc["prompt_tokens"], "completion": acc["completion_tokens"]})
    smoke = root / "smoke/case_records/sample.json"
    if smoke.exists():
        result = read(smoke)["result"]
        counters["smoke"].update(usage(result["model_calls"]))
        counters["smoke"].update({"arms": 1, "success": int(result["status"] == "succeeded")})
    save_csv(root / "attempts.csv", trials)
    save_csv(root / "calls.csv", ledger)
    paired_cases = []
    for r in chosen:
        row = {k: r[k] for k in ("id", "group", "complete", "min_edits", "f0", "upper", "optimum",
                                 "score0", "holdout0", "k", "input_sha")}
        row["extra_search_f"] = (r["search_control"] or {}).get("f")
        for a in ARMS:
            row[a+"_source"] = "retry" if (r["id"], a) in changed else "initial"
            row.update({a+"_"+k: r[a][k] for k in ("status", "f", "score", "holdout", "new", "matched_best",
                          "wall", "calls", "tools", "tool_errors", "known_tokens", "unknown", "trace_sha256")})
        paired_cases.append(row)
    save_csv(root / "cases.csv", paired_cases)
    totals = sum(counters.values(), Counter())
    counters["total"] = totals
    require(sum(t["main"] for t in trials) == len(chosen)*3, "Duplicated or missing primary result")
    sets = {"main": [r for r in chosen if r["complete"]], "first": [r for r in batches["initial"][1] if r["complete"]]}
    for tag, (_, data) in batches.items():
        if tag in ("window", "compact"):
            sets[tag] = [r for r in data if r["complete"]]
    for label in LABELS:
        sets[label+"_main"] = [r for r in sets["main"] if r["group"] == label]
    strong = ("public", "stress", "extra")
    sets["strong"] = [r for r in sets["main"] if r["group"] in strong]
    sets["headroom"] = [r for r in sets["strong"] if r["optimum"] is None or r["optimum"] > r["f0"] + EPS]
    stats = {k: summarize(v) for k, v in sets.items()}
    (root / "summary.json").write_text(json.dumps({"usage": counters, "paired": stats}, indent=2), encoding="utf8")
    return batches, groups, changed, counters, stats


CSS = """
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#19354b;background:#f6f8fc}
body{max-width:1160px;margin:auto;padding:20px}a{color:#006c7e;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.65rem}h2{font-size:1.22rem;margin-top:28px}p{line-height:1.65}small{color:#506679}
table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;background:white}
td,th{padding:9px;border-bottom:1px solid #dee4e8;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th{color:#426476;background:#e3edef}div{overflow:auto}pre{font:14px/1.6 Consolas,monospace;white-space:pre-wrap;
overflow-wrap:anywhere;background:#f1f6f6;padding:10px;max-height:65vh;overflow:auto}
details{background:white;border:1px solid #d7e4ea;padding:9px;border-radius:6px;margin:.5em 0}summary{cursor:pointer}
strong{color:#007361}em{color:#b04b16;font-style:normal}nav{margin:1em 0}span{font-size:.9em;color:#506679}
"""


def head(title):
    return ('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>'+CSS+'</style><body>')


def detail(label, data):
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, indent=2)
    return f"<details><summary>{escape(label)}</summary><pre>{escape(data)}</pre></details>"


def table(columns, rows):
    return ("<div><table><thead><tr>"+"".join(f"<th>{x}</th>" for x in columns)+"</tr></thead><tbody>"+
            "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table></div>")


def attempt_page(tag, record, selected):
    title = TITLES[tag]+" · "+record["arm"]+(" · 主实验采用" if selected else "")
    calls = record["model_calls"]
    count = usage(calls)
    status = escape(record["status"])
    body = [f'<h2 id="{tag}-{record["arm"]}">{title}</h2>',
            f'<p>{status}　{record["initial_value"]:.7g} → {record["final_value"]:.7g}　'
            f'{record["elapsed"]:.1f} 秒　{count["calls"]} 次请求　已知 {count["total_tokens"]:,} Token　'
            f'{count["unknown"]} 次无用量回执</p>',
            detail("终止原因与最终方案", {k: record[k] for k in ("termination_reason", "errors", "final_solution")}),
            detail("所有候选与精确评分", record["evaluation_history"]),
            detail("工具请求与核验结果", record["verification_history"]),
            detail("各轮决策和实际提交", record["reflection_history"])]
    for i, call in enumerate(calls, 1):
        amount = call.get("usage", {})
        cost = f'{amount["prompt_tokens"]:,} 入 + {amount["completion_tokens"]:,} 出' if amount else "无用量回执"
        body.append(f'<details><summary>{i:02}　轮次 {call["round"]}　{escape(call["stage"])}　{cost}</summary>')
        body.append(detail("发给模型的消息", "\n\n".join(m["role"]+"\n"+m["content"] for m in call["messages"])))
        body.append("<p>模型原始输出</p><pre>"+escape(call.get("response_text") or "未收到输出")+"</pre>")
        body.append(detail("调用状态与工具回执", {k: v for k, v in call.items()
                                                 if k not in ("response_text", "messages", "schema")}))
        body.append("</details>")
    return "\n".join(body)


def browser(root, batches, groups, counters):
    views = root / "views"
    views.mkdir(exist_ok=True)
    pages = [head("反思对照实验 · 逐题核查"), "<h1>反思对照实验 · 逐题核查</h1>",
             "<p>A 独立采样　B 最近一次反馈　C 完整反思。点击题名查看输入、历次模型原文、工具与最终方案。"
             "表中为各题原始目标值，橙色为未完成时保留的可行解。不同任务的原始分数不可相加。</p>",
             '<nav><a href="cases.csv">主实验 CSV</a>　<a href="attempts.csv">逐组结果 CSV</a>　<a href="calls.csv">请求用量 CSV</a>　'
             '<a href="summary.json">统计 JSON</a></nav>']
    for name, records in groups.items():
        links = [f'<a href="#{tag}-{r["arm"]}">{TITLES[tag]} {r["arm"]}</a>' for tag, r, _ in records]
        body = [head(name), '<a href="../index.html">← 对照总表</a>', f"<h1>{escape(name)}</h1>",
                "<nav>"+"　".join(links)+"</nav>", "<p>原题和冻结基线供离线复查。各次请求中的实际输入可以单独展开。</p>",
                detail("原始输入", (root/"inputs"/(name+".json")).read_text(encoding="utf8")),
                detail("固定初始解、三种构造与核验资料", read(root/"frozen"/(name+".json")))]
        body.extend(attempt_page(*rec) for rec in records)
        (views/(name+".html")).write_text("\n".join(body)+"</body></html>", encoding="utf8")
    for tag in ("retry", "compact", "window", "initial"):
        if tag not in batches:
            continue
        data = batches[tag][1]
        title = "主实验（按预定范围替换中断项）" if tag == "retry" else TITLES[tag]
        pages.append(f'<h2>{title}　{sum(r["complete"] for r in data)} / {len(data)} 例三组完成</h2>')
        values = []
        for r in sorted(data, key=lambda t: (list(LABELS).index(t["group"]), t["id"])):
            row = [f'<a href="views/{r["id"]}.html">{escape(r["id"])}</a>', LABELS[r["group"]], f'{r["f0"]:.5f}']
            for a in ARMS:
                num = f'{r[a]["f"]:.5f}'
                if r[a]["status"] != "succeeded":
                    num = "<em>"+num+" *</em>"
                elif r[a]["f"] > r["f0"]+EPS:
                    num = "<strong>"+num+"</strong>"
                row.append(num)
            row += ["—" if r[k] is None else f"{r[k]:.5f}" for k in ("upper", "optimum")]
            values.append(row)
        pages.append(table(["样例", "类型", "初始", "A", "B", "C", "上界 U", "精确最优"], values))
    pages += ["<h2>回执用量</h2>", table(["批次", "调用", "缺回执", "输入", "输出", "已知合计"],
             [[TITLES.get(k, "去重合计")]+[f"{cnt[key]:,}" for key in
              ("calls", "unknown", "prompt_tokens", "completion_tokens", "total_tokens")] for k, cnt in counters.items()]),
              "<p>连通测试单列。无回执请求的计费未知。CSV 覆盖实验调用，未计入连通测试与故障诊断。</p>"]
    (root/"index.html").write_text("\n".join(pages)+"</body></html>", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("merged", type=Path, nargs="?", help="Retried run with unchanged successes")
    args = parser.parse_args()
    root = args.initial.resolve()
    batches, groups, _, counters, stats = collect(root, (args.merged or root).resolve())
    browser(root, batches, groups, counters)
    print("Complete triples:", stats["main"]["n"], "Usage:", dict(counters["total"]))
