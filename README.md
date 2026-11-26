# 云微物理差分雅可比的分支保护与校正交付

简化云相变物理接口的空间支撑与观测。 仓库记录均为本地合成资料，不依赖外部数据服务。

## 数据约定

variables 给变量标识、初值、下限、上限。rows 的线性项和阈值项为回调输入互操作资料，回调读取变量字典，返回逐行值与活跃分支，阈值线性和大于零时开启额外相变倾向。每行支撑为两个权重表的键并集，下面的 physics.py 提供合成物理前向。

控制增量各分量按 control_scale 定义的单位为同一二次惩罚的尺度。constraints 的各 terms 加权增量和保持为零，覆盖所需行在 required_rows 中给出。秩按组可用行对未锁定影响列的最小数值秩检验，奇异值门槛为 1e-8。

活跃分支边界用不会离开该分支且在变量区间内的扰动，两侧均可时允许任一有效差分口径。调整步长以原回调核对，不能跨分支接受校正。

## 读取与核对

在 Python 3.11 环境执行 `python -m pip install -r requirements.txt` 安装数值依赖。
`python -m unittest discover -s tests -v` 读取 `data/exchange.json` 并核对资料结构与关键输入关系。

## 稀疏分支保护雅可比与校正

新增实现位于 `assimilator.py`，只依赖 NumPy。最小用法：

```python
import json
from assimilator import CloudAssimilator

data = json.loads(open("data/exchange.json", encoding="utf-8").read())
assimilator = CloudAssimilator(data)
report = assimilator.run_request(data["requests"][0])
```

如果当前物理步已经有基线回调结果，可传入 `baseline=outcomes(rows, values)`；
该基线不会重复计入请求预算。未传入时，同化器会调用并计数一次 `baseline` 评估。

一次请求的返回报告包含：

- `evaluation_ledger` / `evaluation_summary`：总预算、已用次数、剩余次数，以及
  `baseline`、`group_probe`、`branch_or_crosstalk_retry`、
  `smooth_branch_verification`、`candidate_validation`、`line_search` 分类明细；
- `jacobian.format = "sparse_verified_rows/v1"`：只发布已核实的稀疏行/点；
- `jacobian.evidence`：每个行—变量导数的数值、可用探测侧（`side`，`-1`/`1`）、
  实际步长、评估记录下标、基线/探测分支、半步复核误差和状态；
- 不可核实项使用 `branch_crossed`、`crosstalk`、`inconsistent`、
  `budget_exhausted`、`unavailable` 等显式状态；稠密化时缺失项为 `NaN`，不会变成零；
- `constraints`：每个守恒组的 required-row 覆盖、奇异值、数值秩（门槛 `1e-8`）
  和是否满足 `min_rank`；
- `correction.effective_support`：校正最终实际使用的稀疏行、证据下标、约束、
  锁定列、激活边界和接受步长；
- 候选状态会用原回调核对分支、代价改善和线性化误差。失败时按 `1, 1/2, 1/4, ...`
  缩减步长；仍失败则返回当前状态、零增量和拒用原因，并要求下一轮重建雅可比。

命令行可直接查看完整 JSON 证据报告：

```bash
python -m assimilator data/exchange.json --request-index 0
```

支撑模式由每行 `linear` 与 `threshold` 键并集（或显式 `support` /
`dependency_upper_bounds`）构造，正交着色后才合并扰动；同一 `SupportPattern`
可在不同状态重复使用。变量位于上下界时只选择可行侧；相变阈值边界会优先选择不会
离开基线分支的一侧，意外串扰或翻支则在预算内按 `priority` 补做替代侧、缩步或
单列评估。
