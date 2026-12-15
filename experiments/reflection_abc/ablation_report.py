"""Build the offline experiment browser and derived CSV/JSON tables from verified records."""
import argparse
from collections import Counter
from html import escape
import json
from math import comb
from pathlib import Path
from statistics import mean, median

from ablation import read, trace, write_json
from ablation_audit import EPS, MODES, save_csv

LABEL = {"public":"公开小矩阵", "large":"公开大矩阵", "stress":"已有压力题", "extra":"联合改派",
         "example":"示例指派", "beacon":"信标", "expression":"表达式"}
NAMES = {"B":"最近反馈", "E":"关闭主动工具", "C":"无图谱反思", "D":"图谱反思"}
PV = ("public","large","stress","extra")
METHODS = ("base","fixed","first",*MODES)


def score(r, m):
    if m == "base":
        return r["score0"]
    if m == "fixed":
        return r.get("fixed")
    return r[m]["score"]


def outcome(a, b):
    return 1 if a > b + EPS else -1 if b > a + EPS else 0


def paired(rows, x, y):
    signs = Counter(outcome(score(r,x),score(r,y)) for r in rows)
    n = signs[1] + signs[-1]
    tail = sum(comb(n,k) for k in range(min(signs[1], signs[-1])+1))
    return {"wins":signs[1], "ties":signs[0], "losses":signs[-1],
            "sign_p":min(1., 2*tail/(2**n)), "mean_difference":mean(score(r,x)-score(r,y) for r in rows)}


def summary(rows):
    assignments = all(r["upper"] is not None for r in rows)
    methods = [k for k in METHODS if k!="fixed" or assignments]
    data = {"n":len(rows), "complete":sum(r["complete"] for r in rows),
            "improved":{m:sum(score(r,m) > r["score0"] + EPS for r in rows) for m in methods}}
    if assignments or len(set(r["group"] for r in rows))==1:
        data["mean"] = {m:mean(score(r,m) for r in rows) for m in methods}
    if assignments and all(r["greedy"] for r in rows):
        data["greedy"] = {k:mean(r["greedy"][k]/r["upper"] for r in rows) for k in rows[0]["greedy"]}
        data["greedy"]["best"] = mean(max(r["greedy"].values())/r["upper"] for r in rows)
    if all(r["group"] in ("public","large") for r in rows):
        if min(r["score0"] for r in rows) >= 0.9:
            data["local_effect"] = {m:sum(4*score(r,m)*r["upper"]/r["total_v"] for r in rows) for m in methods}
    if all(r["optimum"] is not None for r in rows):
        data["attained"] = {m:sum(abs(score(r,m)*(r["upper"] or 1)-r["optimum"])<1e-7 for r in rows)
                            for m in methods}
    if all(r["holdout0"] is not None for r in rows):
        data["holdout"] = {m:mean(r[m]["holdout"] for r in rows) for m in MODES}
        data["holdout"]["base"] = mean(r["holdout0"] for r in rows)
    if "mean" in data:
        data["pairs"] = {x+"-"+y:paired(rows,x,y) for x,y in
                         (("D","C"),("C","E"),("C","B"),("D","B"),("B","first"),("D","first"),
                          ("C","fixed"),("D","fixed")) if y in methods}
    for m in MODES:
        rec = [r[m] for r in rows]
        totals = {k:sum(x[k] for x in rec) for k in ("known_tokens","unknown","tokens_in","tokens_out","unreported_reserve",
                  "calls","tools","tool_errors","protocol_errors","new","graph_queries","graph_citations","graph_errors")}
        totals.update(ok=sum(x["status"]=="succeeded" for x in rec), seconds=mean(x["wall"] for x in rec),
                      median_seconds=median(x["wall"] for x in rec), no_trials=sum(not x["new"] for x in rec),
                      with_evidence=sum(bool(x["graph_records"]) for x in rec),
                      cited=sum(bool(x["graph_citations"]) for x in rec), active=sum(bool(x["graph_queries"]) for x in rec),
                      missed=sum(x["best_seen"] > x["f"]+EPS for x in rec),
                      terminations=dict(Counter(x["termination"] for x in rec)),
                      first_round=sum(bool(r[m]["curve"]) and r[m]["curve"][0]>r["score0"]+EPS for r in rows),
                      later_gain=sum(r[m]["score"] > (r[m]["curve"] or [r["score0"]])[0]+EPS for r in rows))
        data[m] = totals
    return data


def subsets(rows):
    sets = {"all":rows, "pv": [r for r in rows if r["group"] in PV],
            "official":[r for r in rows if r["group"] in ("public","large")],
            "synthetic":[r for r in rows if r["group"] in ("stress","extra")],
            "attainable":[r for r in rows if r["group"] in ("stress","extra") and r["optimum"]>r["f0"]+EPS],
            "all_assignments":[r for r in rows if r["upper"] is not None],
            "pairs":[r for r in rows if r["id"].startswith("pair_")],
            "chains":[r for r in rows if r["id"].startswith("chain_")]}
    for name in LABEL:
        sets[name] = [r for r in rows if r["group"]==name]
    for name in ("pv","all","official","synthetic"):
        sets[name+"_complete"] = [r for r in sets[name] if r["complete"]]
    for a,b in (("C","D"),("B","C"),("C","E")):
        sets[a+b+"_complete"] = [r for r in sets["pv"] if all(r[m]["status"]=="succeeded" for m in (a,b))]
    return {k:summary(v) for k,v in sets.items() if v}


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#182c42;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1380px;margin:auto;padding:30px 3.4%}h1{font-size:clamp(24px,3vw,35px);letter-spacing:-.025em;line-height:1.3;margin:.45em 0}
h2{margin:28px 0 9px;font-size:21px}h3{margin:0;color:#47657d;font-size:13px;letter-spacing:.04em}
p{margin:.55em 0}small,aside{color:#526980}a{color:#075184;text-decoration:none}a:hover{text-decoration:underline}
header{padding:24px;color:white;background:#122d45;border-radius:15px}header h3{color:#88dfce}header p{color:#d5e1ef}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;margin:16px 0}
article,details,.scroll{background:white;border:1px solid #dce4ec;border-radius:12px;overflow:auto}
article{padding:16px 20px}article b{display:block;font-size:26px;letter-spacing:-.02em}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:10px 14px;border-bottom:1px solid #e4eaf0}tr:last-child td{border:0}th{background:#e4edf5;color:#294158;font-weight:600}
td:first-child,th:first-child{text-align:left}tr:hover td{background:#f4fafb}.up{color:#006951;font-weight:700}.partial{color:#a7440c}
details{margin:10px 0;padding:12px 16px}details details{border-radius:7px}
summary{cursor:pointer;color:#114d73;font-weight:600}pre{max-height:570px;white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;background:#f5f8fa;padding:12px;font:13px/1.6 Consolas,monospace}
nav{display:flex;gap:9px;flex-wrap:wrap;padding:10px 0}select,input,nav a{font:inherit;border:1px solid #ccd8e1;background:white;border-radius:7px;padding:7px 12px;color:#153f60}
[id]{scroll-margin-top:14px}strong{color:#047654}header strong{color:#a1ece1}
"""


def page(title, content):
    return ('<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            +'<title>'+escape(title)+'</title><style>'+STYLE+'</style><body><main>'+content+'</main></body></html>')


def table(cols, rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in cols)
            +'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')


def tr(cells, attr=""):
    return f'<tr {attr}>'+''.join('<td>'+str(c)+'</td>' for c in cells)+'</tr>'


def block(title,data):
    raw = data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,indent=2)
    return '<details><summary>'+escape(title)+'</summary><pre>'+escape(raw)+'</pre></details>'


def case_page(out,r):
    name = r["id"]
    fmt = lambda f:f"{f:.8f}".rstrip("0").rstrip(".")
    title = '<nav><a href="../index.html">← 全部样例</a>'+''.join(f'<a href="#{m}">{label}</a>' for m,label in NAMES.items())+'</nav>'
    title += f'<header><h3>{LABEL[r["group"]]}　/　{r["wave"]+1} 批</h3><h1>{name}</h1><p>起点 {fmt(r["f0"])}'
    if r["upper"]:
        title += '　上界 '+fmt(r["upper"])+'　起点 F/U '+format(r["score0"],".4%")
    if r["optimum"] is not None:
        title += '　已知可达最优 '+fmt(r["optimum"])
    body = title+'</p></header><h2>共同起点和对照</h2>'
    body += block("原始输入（表达式留出数据只在离线核验使用）",read(out/"inputs"/(name+".json")))
    body += block("冻结基线、构造和评分依据", read(out/"frozen"/(name+".json")))
    body += block("B 组首次调用的最佳可行结果",r["first"])
    if r.get("continuation"):
        body += block("固定搜索的独立结果，未送入任何模型",r["continuation"])
    for m in MODES:
        rec = r[m]
        raw = trace(out/rec["file"])
        tag = "完成" if rec["status"]=="succeeded" else "部分完成"
        body += f'<h2 id="{m}">{m}　{NAMES[m]}　·　{tag}</h2>'
        body += f'<p>最终值 <strong>{fmt(rec["f"])}</strong>　{rec["known_tokens"]:,} Token　{rec["wall"]:.2f} 秒　{rec["calls"]} 次请求　{rec["tools"]} 次工具</p>'
        body += block("最终方案和终止原因", {k:raw[k] for k in ("final_solution","final_value","final_score","termination_reason","errors")})
        if m=="D":
            body += block("知识图谱检索、来源与引用",raw["knowledge_graph"])
        for n, c in enumerate(raw["model_calls"],1):
            usage = c.get("usage",{}).get("total_tokens")
            error = c.get("protocol_error",c.get("error"))
            label = f'{n:02d}　{c["stage"]}　·　第 {c["round"]} 轮　·　{usage if usage is not None else "用量未知"} Token'
            if error:
                label += '　·　异常'
            body += '<details><summary>'+escape(label)+'</summary>'
            if error:
                body += '<p class="partial">'+escape(error)+'</p>'
            body += block("模型原始输出", c.get("response_text","未取得回复正文"))
            body += block("实际输入消息（原始字符串）",c["messages"])
            body += block("调用统计和协议", {k:v for k,v in c.items() if k not in ("response_text","messages","receipts")})
            if "receipts" in c:
                body += block("该次试算回执",c["receipts"])
            body += '</details>'
        body += block("全部工具调用与试验结果",raw["verification_history"])+block("候选评分",raw["evaluation_history"])
        body += block("反思与选择记录",raw["reflection_history"])
    return page(name,body)


def report(out):
    rows = sorted(read(out/"audit.json"),key=lambda r:(list(LABEL).index(r["group"]),r["id"]))
    stats = subsets(rows)
    write_json(out/"summary.json",stats,out)
    views = out/"views"
    views.mkdir(exist_ok=True)
    total = stats["all"]
    pv = stats["pv"]
    tokens = sum(total[m]["known_tokens"] for m in MODES)
    header = f'<header><h3>B05　/　2026.12.14　/　Qwen3.8-27B</h3><h1>反思与知识图谱消融实验</h1><p>{len(rows)} 道题　·　{len(rows)*4} 组模型记录　·　温度 0　·　每题最多 3 轮</p></header>'
    cards = [('默认指派基线',format(pv["mean"]["base"],".4%"),'公开和压力数据共 28 题'),
             ("D 图谱反思",format(pv["mean"]["D"],".4%"),'按全部 28 题等权计算 F/U'),
             ("D 相对 C",format(100*pv["pairs"]["D-C"]["mean_difference"],"+.4f"),'指派题平均差值，单位为百分点'),
             ("已知用量",f'{tokens:,}',f'四组共 {sum(total[m]["calls"] for m in MODES)} 次请求')]
    body = header+'<div class="grid">'+''.join(f'<article><h3>{k}</h3><b>{v}</b><aside>{tip}</aside></article>' for k,v,tip in cards)+'</div>'
    body += '<h2>同题比较</h2><p>前两列任务用平均 F/U，信标用平均红蓝分差。各组均保留未完成时的合法结果。U 不保证可达。</p>'
    metrics = []
    for m,label in [("base","初始解"),("fixed","固定搜索"),("first","B 首次调用")]+[(m,m+" "+NAMES[m]) for m in MODES]:
        cells=[label]+[f'{stats[k]["mean"][m]:.4%}' for k in ("official","synthetic","pv")]
        cells += [f'{stats["beacon"]["mean"][m]:.2f}' if m!="fixed" else "—"]
        cells += ([f'{total[m]["ok"]}/{len(rows)}',f'{total[m]["seconds"]:.1f}',f'{total[m]["known_tokens"]:,}'] if m in MODES else ["—"]*3)
        metrics.append(tr(cells))
    body += table(["方案","公开 10","压力 18","指派 28","信标 4","全题完成","均时 / 秒","总 Token"],metrics)
    body += '<p><small>B 只用最近一次反馈，由程序择优。E 关闭主动工具，C 保留工具和跨轮记忆，D 再加入图谱。后三组由模型明确提交。首次调用复用 B 的第一条回复，未额外计费。</small></p>'
    body += '<h2>逐题结果</h2><p>点击题名查看原始输入、每次模型消息、完整输出和执行回执。点击数值直达对应组。<strong>绿色表示优于初始解</strong>，<span class="partial">* 表示流程未完成</span>。这里展示原始值。</p>'
    body += '<nav><input id="q" placeholder="查找题名"><select id="group"><option value="">全部任务</option>'+''.join(f'<option value="{k}">{v}</option>' for k,v in LABEL.items())+'</select><select id="filter"><option value="">全部结果</option><option value="gain">D 改善</option><option value="partial">有组未完成</option><option value="diff">D 与 C 不同</option></select></nav>'
    lines, records, partials = [], [], []
    for r in rows:
        name = r["id"]
        link = "views/"+name+".html"
        (out/link).write_text(case_page(out,r),encoding="utf8")
        cells = [f'<a href="{link}">{name}</a>',LABEL[r["group"]]]
        flat = {k:r[k] for k in ("id","group","source","wave","f0","score0","upper","optimum","min_edits","holdout0","complete")}
        flat.update({k:r["greedy"].get(k) for k in ("regret_desc","strength_desc","input")})
        for m in METHODS:
            x = score(r,m)
            f = None if x is None else x*(r["upper"] or 1)
            flat[m+"_f"], flat[m+"_score"] = f,x
            value = "—" if f is None else f"{f:.4f}".rstrip("0").rstrip(".")
            cl = 'up' if f is not None and f>r["f0"]+EPS else ''
            if m in MODES:
                flat[m+"_status"] = r[m]["status"]
                if r[m]["status"] != "succeeded":
                    rec = r[m]
                    raw = trace(out/rec["file"])
                    budget = raw["execution_statistics"]["budget"]
                    partials.append({"case": name, "arm": m, "group": r["group"],
                                     "termination": rec["termination"], "detail": " | ".join(rec["errors"]),
                                     "last_stage": raw["model_calls"][-1]["stage"] if rec["calls"] else "",
                                     "calls": rec["calls"], "tools": rec["tools"], "new": rec["new"],
                                     "used_tokens": rec["known_tokens"], "remaining_tokens": budget["case_tokens"]["remaining"],
                                     "seconds": rec["wall"], "remaining_seconds": budget["remaining_seconds"],
                                     "initial": r["f0"], "best_seen": rec["best_seen"], "retained": rec["f"],
                                     "record": rec["file"]})
                flag = '' if r[m]["status"]=="succeeded" else '<span class="partial">*</span>'
                value = f'<a class="{cl}" href="{link}#{m}">{value}</a>{flag}'
            cells.append(value)
        records.append(flat)
        tags = ('gain ' if r["D"]["improved"] else '')+('partial ' if not r["complete"] else '')+('diff' if outcome(r["D"]["score"],r["C"]["score"]) else '')
        lines.append(tr(cells, f'data-id="{name}" data-group="{r["group"]}" data-flags="{tags}"'))
    save_csv(out/"cases.csv",records)
    if partials:
        save_csv(out/"partial.csv",partials)
    body += table(["样例","类型","起点","固定搜索","B 首次","B 最近反馈","E 关工具","C 无图谱","D 图谱"],lines)
    body += """<script>
const field = id => document.getElementById(id)
function refresh(){
 for(const el of document.querySelectorAll('tr[data-id]')){
  el.hidden = !el.dataset.id.includes(field('q').value.trim().toLowerCase()) ||
   (field('group').value && el.dataset.group !== field('group').value) || !el.dataset.flags.includes(field('filter').value)
 }
}
document.querySelectorAll('select,input').forEach(el=>el.addEventListener('input',refresh))
</script>"""
    (out/"index.html").write_text(page("B05 按题查阅",body),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root.resolve())
