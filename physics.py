"""云相变试验接口的合成前向。"""
import math


def outcomes(rows, values):
    """返回每个物理行的倾向和活跃分支。"""
    result = {}
    for row in rows:
        baseline = math.fsum(values[name] * w for name, w in row["linear"].items())
        threshold = math.fsum(values[name] * w for name, w in row["threshold"].items())
        if threshold > 0:
            result[row["id"]] = (baseline + row["gain"] * threshold, "active")
        else:
            result[row["id"]] = (baseline, "inactive")
    return result
