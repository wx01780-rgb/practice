# 工业边缘信息服务的主动保护与多资源调度

[完整结果](outputs/report.md) · [数学模型](MODEL.md) · [实验设计](EXPERIMENT.md) · [参数](config.json) · [训练前复核](outputs/review.md)

[GitHub 专属分支](https://github.com/wx01780-rgb/practice/tree/experiment/belief-multiresource-active-recovery) 从 main 已发布的 `027cca549082794c2fa82c33e80d847b144a945d` 独立建立。所有命令以 manufacturing_belief_multiresource_recovery 为当前目录。只涉及合成仿真。

**结论**　唯一一次正式训练使用种子 11、八个并行环境、100000 步。固定验证集选中 10000 步模型。主测试中被动恢复平均成本 493.84，MaskablePPO 为 1082.21。模型频繁构建、释放和重复构建同一服务。四项分布变化测试也未观察到优势。

![主测试成本](outputs/figures/cost.png)

## 复核已发布成果

项目使用 Windows、Python 3.12.14、PyTorch 2.8.0+cpu、SB3 和 sb3-contrib 2.7.0。模型通过 Git LFS 保存。请在独立检出的本分支内使用，先取得 LFS 实体文件。随附的本地交付包已包含权重。下面为 PowerShell 命令。若使用其他平台，请按当地 PyTorch CPU 发行版安装并核对依赖，图表需要可用的中文字体。

```powershell
git lfs pull --include="manufacturing_belief_multiresource_recovery/outputs/models/*"
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu --no-deps
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m pytest -q
& $py verify.py
```

verify.py 复核模型与锁定哈希，从已保存权重重算入选模型的全部验证成本，然后对每个已归档动作重建资源分配、公共冷恢复、驱逐及三项损失。该入口不训练模型。实验实际使用独立虚拟环境，依赖版本见 [pip freeze](requirements.txt)。

## 从头复现

仅在不含 outputs 的单独源码副本中按顺序运行。完成基线后对照 [原始审查记录](outputs/review.md) 检查审计结果。训练入口拒绝复用已有运行日志目录。下列程序均已执行。复核现有成果无需再次训练。

```powershell
& $py -m pytest -q
& $py tune.py
& $py evaluation.py
& $py train.py smoke
& $py train.py formal
& $py locked.py lock
& $py locked.py test
& $py summarize.py
& $py figures.py
& $py behavior.py
& $py verify.py
```

训练采用单线程 CPU，8 个同步环境合计计步。常规每环境每批 256 步，48 个整批后最后一批每环境 212 步。中途保存的是到达检查点时实际使用的策略，当前批次的更新随后完成。末尾保存最终更新权重。计时、压缩文件字节和跨平台浮点细节可能变化。

## 实现与归档

- world.py 生成同一测试工况下所有方法共享的外生轨迹，按时序滤波。engine.py 是环境、贪心与滚动规划共用的状态机。environment.py 暴露 246 维观测与 81 维动作掩码。网络使用当前阶段、后验、风险、保护价值、时间、服务状态、放置、资源与启动时长。服务和节点编号从 0 开始，图文 B1 对应代码节点 0。
- policies.py 为两类贪心、MPC 与未来诊断。evaluation.py 做独立记账和计时。train.py 使用 MaskablePPO 的普通 MLP 与原始负成本奖励。locked.py 固定入选模型和参数后才生成测试轨迹。
- [各检查点验证](outputs/logs/validation.csv)、[逐条验证](outputs/logs/validation_episodes.csv)、[优化日志](outputs/logs/formal/progress.csv)、[模型清单](outputs/manifest/models.json)、[测试种子与哈希](outputs/manifest/test.csv)、[全部指标](outputs/results/summary.csv)、[配对区间](outputs/results/pairs.csv)、[MPC 计算记录](outputs/results/mpc.csv)。
- 逐回合 CSV 与逐步 NPZ 共用工况名 ID、noise、shock、load、startup。outputs/logs 下每组 NPZ 的 events 轴依次为场景、方法、秒、字段。方法顺序为 Reactive、Risk-Greedy、Resource-Greedy、MPC、Clairvoyant、MaskablePPO。字段依次为策略动作、自动启动编码、驱逐位图、决策微秒、规划窗口、路径数、候选数、加权失败、占用成本、启动成本。另存每个工况首条模型轨迹的逐服务状态快照。
- 各维占用率为先求各节点已用量除以对应容量，再等权平均节点和秒。成功率按实际请求数汇总，命中率按所有预部署数汇总。无预部署时不计算命中率。冷启动延迟仅统计成功接管的自动启动，另列从故障起算的时间和成功接管数。决策耗时排除各方法公共的状态更新与遥测滤波，网络按 50 个样本批量均摊，不能直接等同于现场单请求延迟。
