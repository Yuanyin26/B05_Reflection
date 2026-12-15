"""A baseline decision agent, optionally followed by feedback-driven reflection."""

from __future__ import annotations

import copy
import time

from ...llm import ModelRequestError
from ...memory.experience import ExperienceMemory
from ..budget import Budget, BudgetExhausted
from .agent import DecisionAgent
from .evaluation import TaskEvaluator, identity
from .protocol import MODEL_SCHEMA
from .tools import Toolbox


class AdaptiveReflectionController:
    def __init__(self, adapter, settings, *, memory: ExperienceMemory | None = None):
        self.adapter, self.settings = adapter, settings
        self.memory = memory if memory is not None else ExperienceMemory()

    def run(self, request, complete, *, task_id="task", on_best=None):
        started = time.perf_counter()
        budget = request.budget or Budget(self.settings)
        evaluator = TaskEvaluator(self.adapter, request, budget)
        toolbox = Toolbox(self.adapter, evaluator, request, budget)
        description, retrieved, certificate = {}, [], None
        rounds, versions, errors, writes = [], [], [], []
        best = initial = best_evaluation = initial_evaluation = model = None
        failure_count = 0
        termination = "baseline_only" if not self.settings.max_rounds else "max_rounds"
        baseline_seconds = 0.0
        active_phase = "baseline"
        baseline_reference = {}
        interrupted = False
        graph = request.graph if self.settings.max_rounds else None
        graph_context = []

        def evidence_ids():
            result = {"task:specification"} | {item["id"] for item in evaluator.history}
            result |= {item["id"] for item in toolbox.history if item["status"] == "succeeded"}
            if active_phase == "reflection":
                result |= {"memory:" + item["id"] for item in retrieved}
                if graph:
                    result.update(graph.visible)
            if active_phase == "reflection" and request.environment_feedback is not None:
                result.add("feedback:external")
            return result

        agent = DecisionAgent(self.adapter, request, evaluator, toolbox, budget, complete, evidence_ids)

        def set_model(value, origin, number):
            nonlocal model
            model = copy.deepcopy(value)
            versions.append({"version": len(versions) + 1, "round": number, "origin": origin,
                             "status": "hypothesis", "model": copy.deepcopy(value)})

        def context(phase):
            return {
                "task": copy.deepcopy(description), "constraints": copy.deepcopy(request.constraints),
                "baseline_solution": copy.deepcopy(initial), "baseline_evaluation": evaluator.compact(initial_evaluation),
                "baseline_reference": copy.deepcopy(baseline_reference),
                "current_solution": copy.deepcopy(best), "evaluation": evaluator.compact(best_evaluation),
                "baseline_comparison": {"score_gain": best_evaluation["score"] - initial_evaluation["score"],
                                        "objective_gain": best_evaluation["metrics"].get("objective_value", best_evaluation["score"]) - initial_evaluation["metrics"].get("objective_value", initial_evaluation["score"])} if initial_evaluation else None,
                "diagnostics": self.adapter.diagnostics(request.task, best) if best is not None else {},
                "task_model": copy.deepcopy(model), "task_model_status": "LLM hypothesis, not a certified specification",
                "task_model_history": copy.deepcopy(versions),
                "history": [{"round": item["round"], "accepted": item["accepted"], "reason": item.get("reason"),
                             "score_before": item["score_before"], "score_after": item["score_after"],
                             "decision_refs": [{"round": item["round"], "step": step["step"]}
                                               for step in item.get("decision_event", {}).get("steps", [])],
                             "tool_ids": [tool["id"] for step in item.get("decision_event", {}).get("steps", []) for tool in step["tools"]],
                             "committed_candidate_id": agent.by_solution.get(identity(item["decision_event"]["solution"]))
                             if item.get("decision_event", {}).get("committed") else None,
                             "error": item.get("error")}
                            for item in rounds if "after_solution" in item],
                "retrieved_experiences": copy.deepcopy(retrieved) if phase == "reflection" else [],
                "graph_evidence": graph_context if phase == "reflection" else [],
                "external_knowledge": copy.deepcopy(request.external_knowledge) if phase == "reflection" else [],
                "external_feedback": copy.deepcopy(request.environment_feedback) if phase == "reflection" else None,
                "failure_count": failure_count,
                "reconsider_representation_or_strategy": failure_count >= self.settings.replan_after_failures,
                "available_evidence_ids": sorted(evidence_ids()), "remaining_budget": budget.snapshot(),
            }

        try:
            # A constraint-checked initial solution remains a valid fallback
            # even if description/bound preparation exhausts the time budget.
            if request.initial_solution is not None:
                violations = self.adapter.check_constraints(request.task, request.initial_solution, request.constraints)
                if violations:
                    raise ValueError("Invalid initial solution: " + "; ".join(violations))
                initial = best = copy.deepcopy(request.initial_solution)
                if on_best is not None:
                    on_best(copy.deepcopy(best))
            if not isinstance(request.external_knowledge, list) or any(not isinstance(x, dict) for x in request.external_knowledge):
                raise ValueError("External knowledge must be a list of records")
            budget.check_time()
            description = self.adapter.describe(request.task)
            if hasattr(self.adapter, "upper_certificate"):
                certificate = self.adapter.upper_certificate(request.task)
            budget.check_time()
            if graph is None and self.settings.max_rounds and request.initial_solution is not None:
                retrieved = self.memory.retrieve(self.adapter.namespace)
            if request.initial_solution is not None:
                initial_evaluation = evaluator.evaluate(request.initial_solution)
                best_evaluation = copy.deepcopy(initial_evaluation)
                reference_builder = getattr(self.adapter, "baseline_reference", None)
                if reference_builder is not None:
                    baseline_reference = reference_builder(request.task, initial, request.constraints, request.baseline_reference)
                agent.register(initial, "provided_initial")
                if self.settings.max_rounds:
                    active_phase = "reflection"
                    if graph:
                        graph_context = graph.query(automatic=True)
                    set_model(agent.ask("task_analysis", 0,
                                        {**context("reflection"), "instruction": "按任务类型拆解目标、依赖和约束。比较现有参考方案及基线。指派任务分析加入与撤出的边际效应、替代与共享关系。使用图谱经验时注明来源并检验条件。只输出任务模型，尚未验证的解释保留为假设。"},
                                        MODEL_SCHEMA), "provided_initial_analysis", 0)
            else:
                solution, plan, event = agent.decide("baseline", 0, None, lambda: context("baseline"), set_model, settings=self.settings)
                initial_evaluation = evaluator.evaluate(solution)
                initial = best = copy.deepcopy(solution)
                best_evaluation = copy.deepcopy(initial_evaluation)
                event["validation"] = {"accepted": True, "reason": "valid_agent_initial_commit",
                                       "evaluation_id": initial_evaluation["id"]}
                identifier = agent.register(initial, "baseline_commit")
                if on_best is not None:
                    on_best(copy.deepcopy(initial))
                source = next((tool for tool in toolbox.history if tool["id"] == event["candidate_origin"]), None)
                baseline_reference = {
                    "method": "agent_commit", "candidate_id": identifier,
                    "origin": event["candidate_origin"], "decision": plan["diagnosis"],
                    "construction_request": copy.deepcopy(source["request"]) if source else None,
                    "initial_assumptions": copy.deepcopy(event["steps"][0]["plan"]["hypotheses"]),
                    "scope": "初始决策及其依据。完整解和实测值见 baseline_solution、baseline_evaluation。规则与假设可质疑，基线分数固定。",
                }
                agent.stalled_queries = 0
                if graph:
                    graph_context = graph.query(automatic=True)
                elif self.settings.max_rounds:
                    retrieved = self.memory.retrieve(self.adapter.namespace)
            baseline_seconds = time.perf_counter() - started
            active_phase = "reflection"
            for number in range(1, self.settings.max_rounds + 1):
                if self.settings.target_score is not None and self.adapter.target_reached(request.task, best_evaluation, self.settings.target_score):
                    termination = "target_score"
                    break
                record = {"round": number, "before_solution": copy.deepcopy(best), "score_before": best_evaluation.get("score"),
                          "score_after": best_evaluation.get("score"), "accepted": False, "candidates": [], "tools": [], "plan": {}}
                rounds.append(record)
                first_tool = len(toolbox.history)
                try:
                    solution, plan, event = agent.decide("reflection", number, best, lambda: context("reflection"), set_model, settings=self.settings)
                    record.update({"plan": plan, "decision_event": event, "tools": copy.deepcopy(toolbox.history[first_tool:])})
                    budget_final = agent.calls[-1]["budget_final"]
                    if solution is None:
                        remaining = budget.snapshot()["remaining"]
                        unresolved = best_evaluation["metrics"].get("gap_fraction_upper", 0) > 1e-9
                        continue_reflection = (unresolved and not budget_final and number < self.settings.max_rounds and
                                               remaining["llm"] >= 2 and remaining["tool"] > 0)
                        record["reason"] = "continue_unresolved_gap" if continue_reflection else "agent_stop"
                        termination = "max_rounds" if continue_reflection else "model_stop"
                    else:
                        # Only the agent's committed solution participates in acceptance.
                        # Unselected tool candidates never silently replace it.
                        evaluation = evaluator.evaluate(solution)
                        assessment = evaluator.assess(best_evaluation, evaluation)
                        accepted = assessment["verdict"] == "improved" and assessment["verified"]
                        candidate = {"origin": event["candidate_origin"], "selected_by": "llm",
                                     "selected_candidate_id": event["selected_candidate_id"],
                                     "solution": copy.deepcopy(solution), "accepted": accepted,
                                     "evaluation": evaluator.compact(evaluation), "assessment": assessment,
                                     "changes": self.adapter.compare(request.task, best, solution),
                                     "reason": "verified_agent_revision" if accepted else "no_verified_improvement"}
                        record["candidates"].append(candidate)
                        event["validation"] = {"accepted": accepted, "assessment": assessment, "evaluation_id": evaluation["id"]}
                        if accepted:
                            best, best_evaluation = copy.deepcopy(solution), evaluation
                            record["accepted"] = True
                            if on_best is not None:
                                on_best(copy.deepcopy(best))
                        record["reason"] = candidate["reason"]
                    failure_count = 0 if record["accepted"] else failure_count + 1
                    record.update({"score_after": best_evaluation.get("score"), "after_solution": copy.deepcopy(best)})
                    evidence = [c["evaluation"]["id"] for c in record["candidates"]]
                    outcome = "observed_improvement" if record["accepted"] else "no_observed_improvement" if evidence else "not_tested"
                    for lesson in plan["lessons"]:
                        if lesson["claim"].strip():
                            try:
                                writes.append(self.memory.remember(self.adapter.namespace, task_id, lesson, outcome, evidence))
                            except OSError:
                                errors.append("Experience persistence failed")
                    if budget_final:
                        termination = "token_budget_final_decision"
                        break
                    if solution is None and not continue_reflection:
                        break
                    if failure_count >= self.settings.max_no_progress:
                        termination = "no_progress"
                        break
                    if number < self.settings.max_rounds and budget.snapshot()["remaining"]["llm"] == 0:
                        termination = "llm_budget"
                        break
                except (BudgetExhausted, ModelRequestError, ValueError) as exc:
                    interrupted = True
                    record.update({"error": str(exc), "score_after": best_evaluation.get("score"),
                                   "after_solution": copy.deepcopy(best), "tools": copy.deepcopy(toolbox.history[first_tool:]),
                                   "reason": "no_new_agent_commit"})
                    termination = str(exc) if isinstance(exc, BudgetExhausted) else "reflection_error"
                    if not isinstance(exc, BudgetExhausted):
                        errors.append(str(exc))
                    break
        except (BudgetExhausted, ModelRequestError, ValueError) as exc:
            interrupted = True
            termination = str(exc) if isinstance(exc, BudgetExhausted) else "initialization_error"
            if not isinstance(exc, BudgetExhausted):
                errors.append(str(exc))

        if graph:
            graph.finish(task_id, rounds, versions, agent.notes)
        calls = agent.calls
        if best_evaluation is not None and self.settings.target_score is not None and self.adapter.target_reached(request.task, best_evaluation, self.settings.target_score):
            termination = "target_score"
        initial_score = initial_evaluation.get("score") if initial_evaluation else None
        final_score = best_evaluation.get("score") if best_evaluation else None
        initial_value = initial_evaluation["metrics"].get("objective_value", initial_score) if initial_evaluation else None
        final_value = best_evaluation["metrics"].get("objective_value", final_score) if best_evaluation else None
        usage = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            counts = [call.get("usage", {}).get(key) for call in calls]
            usage[key] = sum(counts) if all(type(value) is int for value in counts) else None
        baseline_events = [event for event in agent.history if event["phase"] == "baseline"]
        reflection_events = [event for event in agent.history if event["phase"] == "reflection"]
        completed_rounds = sum("decision_event" in record and "error" not in record for record in rounds)
        reflection_state = ("disabled" if not self.settings.max_rounds else
                            "skipped" if not any(event["steps"] for event in reflection_events) else
                            "partial" if interrupted or errors else "completed")
        incomplete = interrupted or bool(errors) or bool(self.settings.max_rounds and not completed_rounds)
        return {
            "kind": "adaptive_reflection", "adapter": self.adapter.namespace,
            "status": "failed" if best is None else "partial" if incomplete else "succeeded",
            "reflection_execution": {"requested": bool(self.settings.max_rounds), "state": reflection_state,
                                     "completed_rounds": completed_rounds},
            "initial_source": "uncommitted" if initial is None else "agent_commit" if request.initial_solution is None else "provided_initial",
            "initial_solution": copy.deepcopy(initial), "final_solution": copy.deepcopy(best),
            "initial_score": initial_score, "final_score": final_score,
            "initial_value": initial_value, "final_value": final_value,
            "objective_improvement": final_value - initial_value if initial_value is not None and final_value is not None else None,
            "baseline_reference": baseline_reference,
            "upper_bound_certificate": certificate,
            "score_improvement": final_score - initial_score if initial_score is not None and final_score is not None else None,
            "improvement_verified": any(r["accepted"] for r in rounds),
            "initial_evaluation": evaluator.compact(initial_evaluation), "final_evaluation": evaluator.compact(best_evaluation),
            "initial_decision": baseline_events[0] if baseline_events else {
                "source": "provided_initial" if initial is not None else "uncommitted", "agent_origin_verified": False},
            "decision_history": agent.history, "task_model_history": versions,
            "candidate_registry": list(agent.candidates.values()),
            "working_memory": {"known_facts": agent.known_facts, "observations": agent.observations, "decisions": agent.notes},
            "reflection_history": rounds, "evaluation_history": evaluator.history,
            "verification_history": toolbox.history, "model_calls": calls,
            "tool_catalog": toolbox.catalog, "baseline_tool_catalog": toolbox.baseline_catalog,
            "missing_tool_requests": [{"tool_id": t["id"], **copy.deepcopy(t["request"]["arguments"])} for t in toolbox.history
                                      if t["status"] == "succeeded" and t["request"]["name"] == "report_missing_tool"],
            "memory_retrieved": retrieved, "memory_written": writes, "errors": errors, "termination_reason": termination,
            "knowledge_graph": graph.log if graph else {"enabled": False},
            "decision_audit": {"explicit_model_commits": sum(e["committed"] for e in agent.history),
                               "accepted_reflection_commits": sum(r["accepted"] for r in rounds),
                               "automatic_solver_fallback": False, "unselected_probes_auto_accepted": False,
                               "official_effectiveness_verified": False},
            "execution_statistics": {"llm_calls": budget.used["llm"], "tool_calls": budget.used["tool"],
                                     "environment_calls": budget.used["environment"], "budget": budget.snapshot(),
                                     "baseline_llm_calls": sum(c["stage"].startswith("baseline") for c in calls),
                                     "baseline_elapsed_seconds": baseline_seconds,
                                     "accepted_rounds": sum(r["accepted"] for r in rounds),
                                     "elapsed_seconds": time.perf_counter() - started, "token_usage": usage,
                                     "requested_counterfactual_pairs": sum(len(t["request"]["arguments"]["resource_ids"]) * len(t["request"]["arguments"]["target_ids"])
                                                                            for t in toolbox.history if t["status"] == "succeeded" and t["request"]["name"] == "measure_marginals"),
                                     "automatic_reflection_optimizer_used": False,
                                     "numeric_neighbor_evaluations": sum(t.get("result", {}).get("observations", {}).get("candidate_evaluations", 0) for t in toolbox.history)},
            "guarantee_scope": "The model explicitly commits each decision. The host validates feasibility and verified improvement. Tool availability is adapter-specific; task models and lessons remain hypotheses. This does not certify official eligibility, generalization or global optimality.",
        }
