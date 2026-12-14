"""Two sampling controls. Identical generator and validator, different information."""

import json
import time

from b05_reflection.io import unique_object
from b05_reflection.llm import ModelRequestError
from b05_reflection.reflection.adaptive.evaluation import TaskEvaluator, identity
from b05_reflection.reflection.adaptive.protocol import obj, validate
from b05_reflection.reflection.adaptive.tools import Toolbox
from b05_reflection.reflection.budget import BudgetExhausted

PROMPT = """你在做受约束的候选采样。每次按给定目标提出最有希望的可执行完整候选或修改，程序将精确评分择优。
只能使用tools中的工具。优先evaluate_actions（适用于指派）或evaluate_candidate；也可以用compare_candidates提交两份完整方案。
每个请求以current_solution为基础。每项必须有name、arguments、base_candidate_id三个字段。需要时可指定visible_candidates内的base_candidate_id，否则填写null。
相对于当前方案提出具体有潜力的改进，可包含互补的联合修改。每次尽量用足本次给定的请求数，尝试不同候选。
若有last_feedback，利用最近一次试算及当前实测值调整选择。无需写分析、反思或历史。只返回符合response_schema的JSON对象。"""


def make_prompt(common, current, feedback, visible, tools, limit, mode):
    request = {"anyOf": [obj({"name": {"type": "string", "enum": [name]}, "arguments": spec["arguments"],
                               "base_candidate_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}})
                         for name, spec in tools.items()]}
    schema = obj({"requests": {"type": "array", "minItems": 1, "maxItems": limit, "items": request}})
    data = {**common, "current_solution": current["solution"], "evaluation": TaskEvaluator.compact(current),
            "tools": tools, "max_tool_requests": limit, "visible_candidates": visible, "response_schema": schema}
    if mode == "B" and feedback:
        data["last_feedback"] = feedback
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(data, ensure_ascii=False)}], schema


def controls(adapter, request, complete, settings, mode):
    """A samples from the same baseline every time. B retains the incumbent and one receipt."""
    assert mode in {"A", "B"}
    budget = request.budget
    evaluator = TaskEvaluator(adapter, request, budget)
    tools = Toolbox(adapter, evaluator, request, budget)
    task = request.task
    initial = best = evaluator.evaluate(request.initial_solution)
    description = adapter.describe(task)
    description.pop("reasoning_guidance", None)
    ref = getattr(adapter, "baseline_reference", None)
    common = {"task": description, "constraints": request.constraints,
              "baseline_solution": initial["solution"], "baseline_evaluation": evaluator.compact(initial),
              "baseline_reference": ref(task, initial["solution"], request.constraints, request.baseline_reference)
              if ref else {}}
    feedback, recent, errors, rounds, calls = [], {}, [], [], []
    status, reason = "succeeded", "max_rounds"
    try:
        for number in range(1, settings.max_rounds + 1):
            first_tool = len(tools.history)
            before = best
            # Each block allows three tool trials in at most three messages, max two together.
            trial_cap = settings.max_tool_calls // settings.max_rounds
            for step in range(1, settings.max_decision_steps + 1):
                left = trial_cap - (len(tools.history) - first_tool)
                if left <= 0:
                    break
                limit = min(settings.max_verifications_per_round, left)
                current = initial if mode == "A" else best
                visible = {} if mode == "A" else recent
                messages, schema = make_prompt(common, current, feedback, visible, tools.catalog, limit, mode)
                for attempt in range(2):
                    if budget.remaining_time() < 2:
                        raise BudgetExhausted("time_budget_response_reserve")
                    reserve = budget.admit_model(messages, schema)
                    start = time.perf_counter()
                    call = {"round": number, "step": step, "stage": "sample" if not attempt else "sample_retry",
                            "messages": messages, "status": "failed", "token_reserve": reserve}
                    calls.append(call)
                    try:
                        response = complete(call["stage"], number, messages, schema, budget.remaining_time())
                        call.update(status="succeeded", response_text=response.text, model=response.model,
                                    finish_reason=response.finish_reason, usage=response.usage)
                    except ModelRequestError as exc:
                        call["error"] = str(exc)
                        if exc.completion:
                            call.update(usage=exc.completion.usage, response_text=exc.completion.text)
                        raise
                    finally:
                        budget.account_model(call.get("usage", {}), reserve)
                        call["elapsed_seconds"] = time.perf_counter() - start
                    try:
                        batch = json.loads(response.text, object_pairs_hook=unique_object)
                        validate(batch, schema)
                        if any(x["base_candidate_id"] is not None and x["base_candidate_id"] not in visible
                               for x in batch["requests"]):
                            raise ValueError("Unknown base candidate")
                        break
                    except ValueError as exc:
                        call["protocol_error"] = str(exc)
                        if attempt:
                            raise
                        # No quality signal or candidate from a failed response is returned to A.
                feedback, recent = [], {}
                for probe in batch["requests"]:
                    base = visible.get(probe["base_candidate_id"], current["solution"])
                    index = 1 + len(tools.history) - first_tool
                    result = tools.run(probe, base, number, index, candidate_solutions=visible)
                    receipt = {"request": probe, "status": result["status"], "candidates": []}
                    if result["status"] == "failed":
                        receipt["error"] = result["error"]
                    else:
                        receipt["observations"] = result["result"].get("observations", {})
                        for solution in result["result"].get("candidates", []):
                            try:
                                value = evaluator.evaluate(solution)
                            except ValueError as exc:
                                receipt.setdefault("rejected", []).append(str(exc))
                                continue
                            key = "trial:" + identity(solution)[:16]
                            recent[key] = solution
                            receipt["candidates"].append({"id": key, "score": value["score"],
                                                          "objective": value["metrics"].get("objective_value")})
                            decision = evaluator.assess(best, value)
                            if decision["verified"] and decision["verdict"] == "improved":
                                best = value
                    feedback.append(receipt)
                call["receipts"] = feedback
            rounds.append({"round": number, "score_before": before["score"], "score_after": best["score"],
                           "after_solution": best["solution"], "accepted": best is not before})
    except (BudgetExhausted, ModelRequestError, ValueError) as exc:
        status, reason = "partial", str(exc)
        errors.append(reason)
    return {"status": status, "termination_reason": reason, "errors": errors, "model_calls": calls,
            "initial_solution": initial["solution"], "final_solution": best["solution"],
            "initial_score": initial["score"], "final_score": best["score"],
            "initial_value": initial["metrics"].get("objective_value", initial["score"]),
            "final_value": best["metrics"].get("objective_value", best["score"]),
            "evaluation_history": evaluator.history, "verification_history": tools.history,
            "reflection_history": rounds, "execution_statistics": {"budget": budget.snapshot()}}
