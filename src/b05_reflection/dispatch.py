"""Single-pass interpreter for an agent's declarative dispatch order and priorities."""

from __future__ import annotations

import math

from .reflection.adaptive.protocol import array, obj, validate


def dispatch_tool(task):
    n, m = task.shape

    def expression(features):
        term = obj({"weight": {"type": "number", "minimum": -100, "maximum": 100},
                    "factors": {**array({"type": "string", "enum": features}, 4), "minItems": 1}})
        return {**array(term, 6), "minItems": 1}

    return {
        "description": (
            "按你制定的规则对完整矩阵执行一次批量指派，返回一份待确认候选。两个优先级均为若干项之和，"
            "每项为 weight 乘 factors 中所有因子。先执行固定指派和你指定的 pins（可空数组）。"
            "其余资源按 resource_priority 降序处理。peak 为本行最大 p*value，gap 为本行最大与次大 p*value 之差，"
            "mean_p 为行均值，resource_id 为行号。每行选 task_priority 最大的目标，"
            "p 为当前单元格，value 为目标价值，uncovered 为已指派至该目标的资源均未成功的概率，"
            "load 为该目标已有资源数，target_id 为列号。每行处理后更新状态。并列选小编号。"
            "无默认权重，不枚举方案，不改派。结果需要你另行 commit。"),
        "arguments": obj({
            "resource_priority": expression(["peak", "gap", "mean_p", "resource_id"]),
            "task_priority": expression(["p", "value", "uncovered", "load", "target_id"]),
            "pins": array(obj({"resource_id": {"type": "integer", "minimum": 1, "maximum": n},
                               "target_id": {"type": "integer", "minimum": 1, "maximum": m}}), n),
        }),
    }


def dispatch(task, constraints, arguments):
    """No defaults, search or scoring. The caller must validate the complete result."""
    validate(arguments, dispatch_tool(task)["arguments"], "dispatch")
    n, m = task.shape
    result = [0] * n
    uncovered, load = [1.0] * m, [0] * m

    def assign(i, j):
        result[i] = j + 1
        uncovered[j] *= 1 - task.P[i][j]
        load[j] += 1

    fixed = constraints.get("fixed_assignments", {})
    if not isinstance(fixed, dict):
        raise ValueError("Invalid fixed_assignments")
    for key, target in fixed.items():
        if (not str(key).isdecimal() or not 1 <= int(key) <= n
                or type(target) is not int or not 1 <= target <= m or result[int(key) - 1]):
            raise ValueError("Invalid fixed assignment")
        assign(int(key) - 1, target - 1)
    for pin in arguments["pins"]:
        i, j = pin["resource_id"] - 1, pin["target_id"] - 1
        if result[i]:
            raise ValueError("Duplicate pin or fixed resource")
        assign(i, j)

    def priority(terms, **values):
        score = math.fsum(t["weight"] * math.prod(values[f] for f in t["factors"]) for t in terms)
        if not math.isfinite(score):
            raise ValueError("Non-finite dispatch priority")
        return score

    def row_key(i):
        row = task.P[i]
        values = sorted((p * v for p, v in zip(row, task.v)), reverse=True)
        return priority(arguments["resource_priority"], peak=values[0], resource_id=i + 1,
                        gap=values[0] - (values[1] if m > 1 else 0), mean_p=sum(row) / m)

    for i in sorted((i for i in range(n) if not result[i]), key=row_key, reverse=True):
        chosen = max(range(m), key=lambda j: priority(
            arguments["task_priority"], p=task.P[i][j], value=task.v[j],
            uncovered=uncovered[j], load=load[j], target_id=j + 1))
        assign(i, chosen)
    return {"results": result}
