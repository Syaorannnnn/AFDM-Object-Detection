# AFDM 目标检测仿真项目

基于 AFDM 波形的目标检测技术研究，对比 OFDM 与 AFDM 在双色散信道下的检测性能。

## 项目结构

- `src/` -- 核心库模块（扁平结构，裸名导入）
- `experiments/` -- 实验脚本（调用 src/ 模块运行仿真）
- `tests/` -- pytest 单元测试
- `outputs/` -- 仿真产物（图表、CSV）
- `docs/` -- 文档与记忆

## 运行方式

实验脚本通过 sys.path.insert 注入模块路径：

```python
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
```

测试通过 sys.path.insert 注入模块路径：

```python
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
```

## 命名规范

- 阶段代号：P10-Janus-v1
- commit 前缀：feat(P10-Janus-v1): ...

## 技术栈

Python 3 + NumPy + SciPy + Matplotlib + pytest
