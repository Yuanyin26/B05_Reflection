"""The same LLM decision agent plans, observes tools and explicitly commits.

Tools propose candidates; neither this runtime nor a numerical constructor picks
the final candidate for the agent. Evaluation and acceptance remain host duties.
"""

from __future__ import annotations

import copy
import json
import time

from ...llm import Completion, ModelRequestError
from ..budget import BudgetExhausted
from .evaluation import identity
from .protocol import SYSTEM, decision_schema, parse


AGENT_SYSTEM = SYSTEM + """
Use query to request advertised tools, commit to explicitly select one candidate ID or provide one complete
solution, and stop only when an existing committed solution is available.
For query, selection.candidate_id and selection.solution must BOTH be null.
Put a tool's starting candidate only in verification_requests[].base_candidate_id.
For commit, verification_requests must be empty and exactly one selection field
must be non-null. For stop, verification_requests must be empty and both selection
fields must be null. Never combine these actions in the same response.
A tool result is a proposal, not a committed action. The runtime will not choose an
unselected tool candidate for you. Do not invent candidate IDs. A base_candidate_id
selects a known candidate as a tool's base; null uses the current committed solution.
When task_model is null, supply a complete model_revision describing your understanding.
Keep explanations brief. Prefer available candidate IDs over copying long arrays.
Use working_memory: it retains all queried input facts, prior tests and decisions
across steps and rounds. Do not reread known data or repeat a failed test unchanged.
Round history uses references to avoid copying full records twice. Resolve each
decision_ref by (round,step) in working_memory.decisions, each tool_id in
working_memory.observations, and each candidate ID in available_candidates.
Those records retain every complete plan, observation and candidate; no evidence
has been discarded. task_model_history retains every decomposition revision.
When feedback contradicts a prediction, identify the failed assumption and test a
different hypothesis. Keep the task decomposition unless evidence calls for revision.
A losing isolated change does not refute a joint change. An action batch is one
experiment, so intermediate loss or temporary unassignment need not be rejected.
Before stopping, explain what has been tested, what remains uncertain, and why
another distinct test is not worthwhile within the remaining budget. Local failure
does not certify global optimality. The environment never recommends a next edit.
Before requesting execution, align the claimed plan with the exact resource/target
IDs and numerical premises in your tool arguments. A premise mismatch is an execution
error: correct the plan or its premise, rather than treating it as a losing experiment.
A previously_evaluated candidate is the same complete solution, even if the wording
or edit sequence differs. Its repeated score supplies no new independent evidence.
When a prediction fails, check the executed IDs and measured facts before rejecting
the strategy. Report a best-tested solution as such; a global-optimum claim requires
a separate certificate, which local candidate scores do not provide.

反思流程：先理解完整任务并拆解子问题，再比较各参考策略的规则、完整方案和固定基线。
每轮保持既有拆解，依据上一轮的分析、假设、操作与结果修订子问题方案；只有证据表明划分有误才重构。
对分配问题，必须同时考虑资源加入某目标的增量、从原目标撤出的减量及替代资源的机会成本。
不能只找目的地最高概率；单项亏损也可能通过互补组合获得收益。工具只能核算你指定的数据和方案。
先提出可检验假设与预期，再调用工具试验并记录。可用measure_marginals核算你选择的资源与目标，
用evaluate_actions或evaluate_candidate试算完整方案。把你判断可合并的候选交给merge_candidates，
它只合并明确选中的改动；即使单项都提高，合并后也必须重新计分。冲突须由你解决，工具不会替选。
比较所有已验证候选，按assessment_from_current排除验收策略拒绝的方案，在可接受候选中明确commit最高分。
被拒绝的候选仍可作为后续试验起点，但不能因原始得分高而强制提交，也不阻止合法停止。
固定最初基线用于衡量反思总提升，
固定上界U用于F/U与距离；U不是可达解，距离不保证还能提升这么多。评分不提供下一步编辑建议。
本轮收益很小或仍有上界差距时，下一轮应检验不同假设，不能把少数失败试验当成最优证明。
有未解决的上界差距且轮次/工具预算尚余时，控制器可能把stop视作结束本轮并继续下一轮；
看到history中的continue_unresolved_gap后，应检验不同假设或记录具体缺失能力，避免重复停止。
如果没有工具支持所需行为，用report_missing_tool记录能力、输入、期望输出和原因，等待单独实现。
不得自己写Python、脚本或任意代码来执行工具目录之外的操作。
"""


def repair_instruction(previous, schema):
    """Explain action conflicts without silently changing the model's decision."""
    allowed = schema.get("properties", {}).get("decision", {}).get("enum", [])
    try:
        action = json.loads(previous).get("decision")
    except (ValueError, TypeError, AttributeError):
        action = None
    instruction = "Correct the JSON, action or reference error. Do not invent observations or candidate IDs."
    if allowed:
        instruction += " Allowed actions at this step: " + ", ".join(allowed) + "."
    if action == "query" and action in allowed:
        instruction += (" For query, selection.candidate_id and selection.solution MUST BOTH be null."
                        " Keep the intended starting candidate only in verification_requests[].base_candidate_id."
                        " The existing committed solution is retained automatically; query does not commit a candidate.")
    elif action == "query":
        instruction += " Tools are unavailable at this step. Commit a known candidate or a complete solution, or stop only if allowed."
    elif action == "commit":
        instruction += " For commit, use verification_requests=[] and exactly one non-null selection field: candidate_id OR solution."
    elif action == "stop":
        instruction += " Stop is allowed only with an existing committed solution, verification_requests=[], and both selection fields null."
    return instruction


def merge_facts(destination, incoming):
    """Retain immutable measured facts without duplicating overlapping reads."""
    for key, value in incoming.items():
        if key not in destination:
            destination[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(destination[key], dict):
            merge_facts(destination[key], value)
        elif destination[key] != value:
            raise ValueError("Conflicting immutable tool observations")


class DecisionAgent:
    def __init__(self, adapter, request, evaluator, toolbox, budget, complete, evidence_ids):
        self.adapter, self.request, self.evaluator = adapter, request, evaluator
        self.toolbox, self.budget, self.complete = toolbox, budget, complete
        self.evidence_ids = evidence_ids
        self.calls, self.history = [], []
        self.candidates, self.by_solution = {}, {}
        self.known_facts, self.observations, self.notes = {}, {}, []

    def response_reserve(self):
        """Reserve recent provider latency before starting a query/commit pair."""
        measured = [c for c in self.calls if c.get("status") == "succeeded" and c.get("elapsed_seconds", 0) > 0]
        decisions = [c for c in measured if not c["stage"].startswith("task_analysis")]
        recent = (decisions or measured)[-3:]
        estimate = sum(c["elapsed_seconds"] for c in recent) / len(recent) if recent else 0
        return max(2.0, 1.5 * estimate + 1.0)

    def remember(self, result):
        observations = copy.deepcopy({key: value for key, value in result.get("result", {}).items() if key != "candidates"})
        name = result["request"]["name"]
        if result["status"] == "succeeded":
            for field in self.toolbox.catalog[name].get("persistent_fields", []):
                value = observations.get("observations", {}).pop(field, {})
                merge_facts(self.known_facts.setdefault(field, {}), value)
        self.observations[result["id"]] = {
            "request": copy.deepcopy(result["request"]), "status": result["status"],
            "observations": observations, "candidate_ids": result.get("candidate_ids", []),
            "candidate_feedback": copy.deepcopy(result.get("candidate_feedback", {})),
            "error": result.get("error"), "candidate_errors": result.get("candidate_errors", []),
        }

    def ask(self, stage, number, content, schema, tools=None, *, check=None, step=0):
        previous = repair_error = None
        for attempt in range(2):
            if self.budget.remaining_time() < self.response_reserve():
                raise BudgetExhausted("time_budget_response_reserve")
            if (attempt and (self.budget.snapshot()["remaining"]["llm"] == 1 or self.budget.remaining_time() < 2 * self.response_reserve())
                    and "selection" in schema.get("properties", {})):
                # A repaired query must not spend the final call on a proposal
                # that the agent can no longer explicitly commit.
                schema = copy.deepcopy(schema)
                schema["properties"]["decision"]["enum"] = [
                    action for action in schema["properties"]["decision"]["enum"] if action != "query"]
                schema["properties"]["verification_requests"]["maxItems"] = 0
                schema["anyOf"] = [rule for rule in schema["anyOf"]
                                   if rule["properties"]["decision"]["enum"] != ["query"]]
                content = {**content, "tools": {}, "max_tool_requests": 0, "final_step": True}
            self.budget.consume("llm")
            payload = copy.deepcopy(content)
            payload["response_schema"] = copy.deepcopy(schema)
            payload["working_memory"] = copy.deepcopy({"known_facts": self.known_facts,
                                                      "observations": self.observations, "decisions": self.notes})
            if repair_error is not None:
                payload.update({"previous_invalid_response": previous, "protocol_error": repair_error,
                                "repair_instruction": repair_instruction(previous, schema)})
            messages = [{"role": "system", "content": AGENT_SYSTEM},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
            record = {"stage": stage + ("_repair" if attempt else ""), "round": number, "step": step,
                      "messages": messages, "schema": copy.deepcopy(schema), "status": "failed"}
            self.calls.append(record)
            started = time.perf_counter()
            try:
                response = self.complete(record["stage"], number, messages, schema, self.budget.remaining_time())
                raw = response.text if isinstance(response, Completion) else response
                if not isinstance(raw, str):
                    raise ValueError("Model callback must return text or Completion")
                record.update({"status": "succeeded", "response_text": raw,
                               "usage": response.usage if isinstance(response, Completion) else {},
                               "model": response.model if isinstance(response, Completion) else None,
                               "finish_reason": response.finish_reason if isinstance(response, Completion) else None})
            except (ModelRequestError, ValueError) as exc:
                record["error"] = str(exc)
                partial = getattr(exc, "completion", None)
                if partial is not None:
                    record.update({"response_text": partial.text, "usage": partial.usage,
                                   "model": partial.model, "finish_reason": partial.finish_reason})
                raise
            finally:
                record["elapsed_seconds"] = time.perf_counter() - started
            try:
                value = parse(raw, schema, self.evidence_ids(), tools)
                if value != json.loads(raw):
                    record["format_normalized"] = "moved tool request metadata out of arguments; no decision/action changes"
                if check is not None:
                    check(value)
                return value
            except ValueError as exc:
                record["protocol_error"] = str(exc)
                if attempt or self.budget.snapshot()["remaining"]["llm"] <= 0:
                    raise
                repair_error, previous = str(exc), raw

    def register(self, solution, origin):
        key = identity(solution)
        if key in self.by_solution:
            return self.by_solution[key]
        evaluation = self.evaluator.evaluate(solution)
        identifier = f"candidate:{len(self.candidates) + 1}"
        self.candidates[identifier] = {"id": identifier, "solution": copy.deepcopy(solution),
                                       "evaluation": evaluation, "origin": origin}
        self.by_solution[key] = identifier
        return identifier

    def candidate_summaries(self, current_evaluation=None):
        return [{"id": item["id"], "origin": item["origin"],
                 "evaluation": self.evaluator.compact(item["evaluation"]), "solution": copy.deepcopy(item["solution"]),
                 "assessment_from_current": self.evaluator.assess(current_evaluation, item["evaluation"])
                 if current_evaluation is not None else None}
                for item in self.candidates.values()]

    def decide(self, phase, number, current, context, set_model, *, settings):
        event = {"phase": phase, "round": number, "steps": [], "selected_by": "llm", "committed": False}
        self.history.append(event)
        for step in range(1, settings.max_decision_steps + 1):
            remaining = self.budget.snapshot()["remaining"]
            can_query = (step < settings.max_decision_steps and remaining["llm"] >= 2 and
                         self.budget.remaining_time() >= 2 * self.response_reserve())
            if phase == "reflection" and not settings.active_verification:
                can_query = False
            limit = min(settings.max_verifications_per_round, remaining["tool"]) if can_query else 0
            available = self.toolbox.catalog if limit else {}
            state = context()
            current_evaluation = self.evaluator.evaluate(current) if current is not None else None

            def eligible(evaluation):
                if current_evaluation is None:
                    return True
                assessment = self.evaluator.assess(current_evaluation, evaluation)
                return assessment["verified"] and assessment["verdict"] in {"improved", "equivalent"}

            content = {**state, "phase": phase, "decision_step": step, "tools": available,
                       "max_tool_requests": limit, "available_candidates": self.candidate_summaries(current_evaluation),
                       "model_response_reserve_seconds": self.response_reserve(),
                       "instruction": ("作出初始决策：分析任务，按需查询或构造候选，最后由你明确commit一个方案。初始方案尚未执行，不进行事后反思。"
                                       if phase == "baseline" else
                                       "根据已执行方案的反馈检查原判断，必要时修订任务模型、查询工具，再明确commit修订方案或stop。"),
                       "final_step": not can_query}

            def check(value):
                selection = value["selection"]
                has_id, has_solution = selection["candidate_id"] is not None, selection["solution"] is not None
                if state["task_model"] is None and value["model_revision"] is None:
                    raise ValueError("The first decision must provide a task model")
                if has_id and selection["candidate_id"] not in self.candidates:
                    raise ValueError("Selection cites an unknown candidate ID")
                for request in value["verification_requests"]:
                    base = request["base_candidate_id"]
                    if base is not None and base not in self.candidates:
                        raise ValueError("Tool base cites an unknown candidate ID")
                    if request["name"] == "merge_candidates" and any(key not in self.candidates for key in request["arguments"]["candidate_ids"]):
                        raise ValueError("Merge cites an unknown candidate ID")
                if value["decision"] == "query":
                    if not value["verification_requests"] or has_id or has_solution:
                        raise ValueError("Query requires tools and no final selection")
                elif value["decision"] == "commit":
                    if value["verification_requests"] or has_id == has_solution:
                        raise ValueError("Commit requires exactly one candidate ID or complete solution, and no tools")
                    if has_solution:
                        violations = self.adapter.check_constraints(self.request.task, selection["solution"], self.request.constraints)
                        if violations:
                            raise ValueError("Invalid committed solution: " + "; ".join(violations))
                    selected = self.candidates[selection["candidate_id"]]["evaluation"] if has_id else self.evaluator.evaluate(selection["solution"])
                    known = max((item["evaluation"]["score"] for item in self.candidates.values()
                                 if eligible(item["evaluation"])), default=selected["score"])
                    if selected["score"] + 1e-12 < known:
                        raise ValueError("Commit must select a highest-scoring verified known candidate; compare available_candidates and explicitly choose again")
                    if not eligible(selected):
                        raise ValueError("Committed candidate fails the acceptance policy relative to the current solution")
                elif phase == "baseline" or current is None or value["verification_requests"] or has_id or has_solution:
                    raise ValueError("Stop requires an existing committed solution and no pending selection or tools")
                elif any(eligible(item["evaluation"]) and item["evaluation"]["score"] > current_evaluation["score"] + 1e-12
                         for item in self.candidates.values()):
                    raise ValueError("A better verified candidate exists; explicitly commit it before stopping")

            stage = ("baseline_decision" if phase == "baseline" else "reflection") + ("_after_tools" if step > 1 else "")
            plan = self.ask(stage, number, content, decision_schema(self.adapter.solution_schema(self.request.task), available, limit,
                                                                  allow_stop=phase == "reflection" and current is not None),
                            available, check=check, step=step)
            record = {"step": step, "model_call_index": len(self.calls) - 1, "plan": copy.deepcopy(plan), "tools": []}
            event["steps"].append(record)
            self.notes.append({"round": number, "step": step, **copy.deepcopy(plan)})
            if plan["model_revision"] is not None:
                set_model(plan["model_revision"], phase, number)
            if plan["decision"] == "stop":
                event.update({"decision": "stop", "reason": plan["diagnosis"]})
                return None, plan, event
            if plan["decision"] == "commit":
                identifier = plan["selection"]["candidate_id"]
                item = self.candidates.get(identifier)
                solution = copy.deepcopy(item["solution"] if item else plan["selection"]["solution"])
                origin = item["origin"] if item else "model_solution"
                if item is None:
                    self.register(solution, origin)
                event.update({"decision": "commit", "committed": True, "selected_candidate_id": identifier,
                              "candidate_origin": origin, "solution": copy.deepcopy(solution)})
                return solution, plan, event
            for request in plan["verification_requests"]:
                base_id = request["base_candidate_id"]
                base = self.candidates[base_id]["solution"] if base_id else current
                index = 1 + sum(t["id"].startswith(f"tool:{number}:") for t in self.toolbox.history)
                result = self.toolbox.run(request, base, number, index,
                                          candidate_solutions={key: item["solution"] for key, item in self.candidates.items()})
                identifiers = []
                feedback = {}
                if result["status"] == "succeeded":
                    for solution in result.get("result", {}).get("candidates", []):
                        try:
                            previous_id = self.by_solution.get(identity(solution))
                            identifier = self.register(solution, result["id"])
                            identifiers.append(identifier)
                            evaluated = self.candidates[identifier]["evaluation"]
                            feedback[identifier] = {"evaluation": self.evaluator.compact(evaluated),
                                                    "previously_evaluated": previous_id is not None,
                                                    "first_origin": self.candidates[identifier]["origin"],
                                                    "evidence_scope": "This complete solution only; repeated evaluations are not independent tests; no global optimality certificate."}
                            if base is not None:
                                before = self.evaluator.evaluate(base)
                                feedback[identifier]["assessment_from_base"] = self.evaluator.assess(before, evaluated)
                                if before.get("score") is not None and evaluated.get("score") is not None:
                                    feedback[identifier]["score_delta_from_base"] = evaluated["score"] - before["score"]
                                    if "objective_value" in before["metrics"]:
                                        feedback[identifier]["objective_delta_from_base"] = evaluated["metrics"]["objective_value"] - before["metrics"]["objective_value"]
                            if self.request.initial_solution is not None:
                                baseline = self.evaluator.evaluate(self.request.initial_solution)
                                feedback[identifier]["score_delta_from_initial_baseline"] = evaluated["score"] - baseline["score"]
                        except (ValueError, TypeError, KeyError) as exc:
                            result.setdefault("candidate_errors", []).append(str(exc))
                result["candidate_ids"] = identifiers
                result["candidate_feedback"] = feedback
                record["tools"].append(copy.deepcopy(result))
                self.remember(result)
        raise ValueError("Decision step limit reached without an explicit commitment")
