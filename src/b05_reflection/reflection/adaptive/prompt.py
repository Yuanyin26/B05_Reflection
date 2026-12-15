"""Build bounded views of a private copy. Evaluation and the audit log keep original data."""

import json


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def assignment_view(payload):
    task = payload["task"]
    problem = task.get("problem", {})
    if task.get("task_type") != "pv_assignment.v1" or "P" not in problem:
        return
    task.pop("target_values", None)  # duplicate of problem.v
    baseline = (payload.get("baseline_solution") or {}).get("results")
    p = problem["P"]
    rows, cols = len(p), len(problem["v"])
    if not baseline:
        task["instruction"] = ("在完整 P、v 上最大化目标。每行指派一次，可多行共享一列。编号从 1 开始。"
                               "请自主判断资源先后、稀缺性和任务取舍。先从目标函数推导加入一行的精确边际价值。"
                               "若用批量工具，请让任务优先级反映该增量，零概率或已完全覆盖时增量应为零。"
                               "uncovered 是原先未成功的概率，影响全部新增价值。避免给概率或负载随意加减常数分。")
        task["objective_change"] = "给目标 j 加一行之前的价值为 value*(1-uncovered)，之后为 value*(1-uncovered*(1-p))。"
        task.pop("reasoning_guidance", None)
    if rows * cols > 4096:
        ids = [1 + i * rows // min(16, rows) for i in range(min(16, rows))]
        targets = {baseline[i-1] for i in ids} if baseline else set()
        for j in range(min(16, cols)):
            if len(targets) >= 16:
                break
            targets.add(1 + j * cols // min(16, cols))
        problem.pop("P")
        problem["P_window"] = {str(i): {str(j): p[i-1][j-1] for j in sorted(targets)} for i in ids}
        task["instruction"] = (
            "最大化完整矩阵上的期望价值。资源必须各指派一次，目标可共享。ID 从 1 开始。"
            "P_window 展示等距资源及其基线目标和补充列，键是原始编号，未显示不代表零。"
            "v 和基线完整。用 read_data 查其他单元格，用 evaluate_actions 只报差异及原始概率。"
            "所有校验与评分在原始完整矩阵执行。" if baseline else
            task["instruction"] + "P_window 为等距抽样，键是原始编号，缺失不代表零。v 完整，批量工具使用全部单元格。")
        task["visible_assignments"] = {str(i): baseline[i-1] for i in ids} if baseline else {}
        reference = payload.get("baseline_reference", {})
        for candidate in reference.get("greedy_candidates", []):
            candidate.pop("resource_order", None)
        for key in ("final_solution", "actual_baseline_solution"):
            reference.pop(key, None)
        if "greedy_candidates" in reference:
            reference["scope"] = "三种完整指派及其排序规则，省略排序过程。实际起点见 baseline_solution。"
    if baseline:
        for item in payload.get("available_candidates", []):
            values = item["solution"]["results"]
            if len(values) > 24:
                diff = {str(i): b for i, (a, b) in enumerate(zip(baseline, values), 1) if a != b}
                if len(encode(diff)) < len(encode(values)):
                    item["solution"] = {"changes_from_baseline": diff}


def _compact_observations(memory):
    for item in memory["observations"].values():
        # Preserve every requested cell, base, loss, gain and net value without
        # repeating long JSON property names for every pair on every turn.
        data = item["observations"].get("observations", {})
        measured = data.get("measurements")
        if measured:
            data["columns"] = ["resource_id", "current_target", "withdrawal_loss",
                               ["target_id", "probability", "insertion_gain_after_withdrawal", "net_single_reassignment_gain"]]
            data["measurements"] = [
                [row["resource_id"], row["current_target"], row["withdrawal_loss"],
                 [[d["target_id"], d["probability"], d["insertion_gain_after_withdrawal"],
                   d["net_single_reassignment_gain"]] for d in row["destinations"]]]
                for row in measured]
        if item["candidate_ids"]:
            # The full solutions and assessments already appear in available_candidates.
            for feedback in item["candidate_feedback"].values():
                feedback.pop("evidence_scope", None)
                if "evaluation" in feedback:
                    ev = feedback["evaluation"]
                    ev["metrics"] = {k: v for k, v in ev["metrics"].items() if k == "objective_value"}
            if len(encode(item["request"]["arguments"])) > 640:
                item["request"]["arguments"] = {"see_candidates": item["candidate_ids"]}
            if "executed_actions" in data:
                data.pop("executed_actions")
        if item["status"] == "failed":
            item["citable"] = False
        for key in ("candidate_errors", "error"):
            if not item[key]:
                item.pop(key)


def compact(payload):
    """Do not mutate any object shared with the runtime."""
    assignment_view(payload)
    memory = payload["working_memory"]
    _compact_observations(memory)
    # Parameter schemas already occur in response_schema.verification_requests.
    if "tools" in payload:
        payload["tools"] = {name: tool["description"] for name, tool in payload["tools"].items()}
    for note in memory["decisions"]:
        if len(encode(note)) > 900:
            if note.get("model_revision"):
                note["model_revision"] = "see task_model_history"
            note["verification_requests"] = [
                {"name": q["name"], "purpose": q["purpose"][:150], "base_candidate_id": q["base_candidate_id"]}
                for q in note["verification_requests"]]
            if note["selection"].get("solution") is not None:
                note["selection"]["solution"] = "see committed_candidate_id in history"
            note["diagnosis"] = note["diagnosis"][:300]
            note["hypotheses"] = [{**h, "claim": h["claim"][:160], "expected_observation": h["expected_observation"][:120]}
                                  for h in note["hypotheses"]]
    if payload.get("task_model_history"):
        payload["task_model_history"][-1]["model"] = "see task_model"
    return payload


def final_view(payload, schema):
    """A last explicit model decision if another tool exchange no longer fits."""
    payload.update(tools={}, response_schema=schema, max_tool_requests=0, final_step=True,
                   instruction="预算仅够收尾。按现有观测明确提交可接受的最佳候选或完整解，或说明依据并停止。不能再请求工具。")
    payload.pop("previous_invalid_response", None)
    for key in ("task_model_history", "diagnostics", "model_response_reserve_seconds"):
        payload.pop(key, None)
    if payload.get("baseline_solution") == payload.get("current_solution"):
        payload["current_solution"] = {"same_as": "baseline_solution"}
    for item in payload["available_candidates"]:
        if item["solution"] == payload.get("baseline_solution"):
            item["solution"] = {"same_as": "baseline_solution"}
    ref = payload.get("baseline_reference", {})
    if ref.get("method") == "agent_commit" and payload["task"].get("task_type") == "pv_assignment.v1":
        # All full tool observations stay in the audit trail. At budget close,
        # the agent can decide from the actual candidates and verified deltas.
        payload["task"].pop("problem", None)
        payload["task"]["instruction"] = "预算收尾，仅复核已试算候选的分数、变更和验收结论。"
        payload["working_memory"] = {"decisions": payload["working_memory"]["decisions"][-1:], "observations": {}}
        payload["graph_evidence"] = []
        payload["retrieved_experiences"] = []
    if "greedy_candidates" in ref:
        payload["baseline_reference"] = {"greedy_candidates": [
            {key: g[key] for key in ("order", "score", "objective_value")} for g in ref["greedy_candidates"]],
            "scope": "Only reference scores repeated for final decision. See fixed baseline."}
    for entry in payload["working_memory"]["observations"].values():
        data = entry["observations"].get("observations", {})
        if "base_assignments" in data and not entry["request"].get("base_candidate_id"):
            data.pop("base_assignments")  # already in the committed solution
    return payload
