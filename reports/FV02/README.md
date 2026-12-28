# FV02 复现与交付

[主报告](../../FV02_REPORT.md) · [GitHub 分支](https://github.com/wx01780-rgb/practice/tree/fv02-optimization) · [代码及检查点 SHA256](../../runs/FV02/freeze.json) · [候选选择及配置 SHA256](../../runs/FV02/choice.json)

使用仓库根目录、Python 3.12、CPU 版 torch 2.8.0、numpy 2.3.5。其余依赖见 [requirements.txt](../../requirements.txt)。不要开启 Python 的优化模式。已有环境使用本机隔离依赖。复核命令在新目录重建统计和图表并逐项比较 CSV。

```sh
python -m fv02.reproduce --verify-only
```

从零复现实验的入口为 **python -m fv02.reproduce**。每次写入新的 runs/FV02-repeat-* 和 reports/FV02-repeat-*，不覆盖来源。该入口按原顺序运行单测、每模型训练一次、检查点冻结、开发比较、末次候选选择、再次检查、主条件和三组压力评估及统计比对。不同平台的数值差异可能影响采样、模型参数和轨迹。原始开发按阶段命令分步执行，复核采用 verify-only 模式，避免再次训练。

|提交|内容与执行顺序|
|---|---|
|159430b55b9dd093f3e2f805ea5b92eb13dd3a7c|原始 MECH01 基线|
|f278b68|任务书、[设计配置](../../configs/FV02_protocol.json)、[原清单](../../configs/FV02_registration.json)|
|819e7f3|A 观测、适配器与双策略损失|
|66b3a16|B 两种风险及条件消息，动作等价性、梯度和信息隔离测试|
|c9a496b|C 逐个模型执行 python -m fv02.train 模型名|
|4e3dfdc|C 运行 python -m fv02.experiment freeze，核对后冻结权重和代码|
|fdb4b51|C 运行 development、select，固定候选|
|4e29f5d|D 运行 main、capacity、arrivals、duration，复算统计|
|E|运行 python -m fv02.stats 与 python -m fv02.figures，当前报告提交由 git log -1 -- FV02_REPORT.md 查看|

冻结文件 SHA256 为 3b614d52618aca7039e8cc5b7bba0d6a95adaf7f26eb730f1a1967eca6b394e9，设计配置为 39db9ca1b08ab38a468ff15fc3cff2996971805d3a83df6588df273761096551。选中 PA-Base 32000 步检查点为 a6d3716e042c43021e0e6dcaa2a32250a697e6c0a56b9bdd967cae9a1946a26c。每套模型 24520 个参数，200 批 × 4 回合 × 40 步，各训练一次，共 128000 步。全批更新 4 轮，Adam 0.0007，裁剪 0.2、梯度上限 0.5、平均熵系数 0.01、价值系数 0.5，γ=1、GAE λ=0.95。累计奖励核验容差 1e−10。

## 数据索引

- [训练](../../runs/FV02/training)中每个数字命名的压缩 JSON 包含截至该批的最近 10 批，共 40 回合。每步含 obs_c、obs_m、state、实际动作 c 和 b、旧 log-prob、分布 pc 和 pm、风险消息 Rc 和 Rm 及状态转移。pt 保存 Actor、V、优化器和随机状态。progress.csv 的 CFL 是检查点所在训练批的采样均值，dev_mean 是确定性开发评估均值。
- [开发](../../runs/FV02/development)包括 12 套检查点和 12 个常量动作，共 960 回合。每个 [主场景](../../runs/FV02/main)和 [容量](../../runs/FV02/capacity)、[到达](../../runs/FV02/arrivals)、[持续时间](../../runs/FV02/duration)场景评估 9 个策略，共 1440 回合。正式表只列四种。每组按种子存一个 .json.gz，使用 json.load(gzip.open(path)) 读出，reference 是同条件参考，results 下每项含 trace 和 CFL。轨迹中 k 为旧动作编号。
- [统计](paired.csv)中 target 为待比较策略，against 为对照，均值差用对照减目标，正为目标较优。trim5 去掉两端各 5%，loo_min 与 loo_max 为逐一去掉一个场景后的范围。max_loss 列保存带符号最小差值。
- 异常记录包括两套无风险模型的确定性动作集中、反馈候选后期退步和首次大文件传输超时。没有追加训练、换种子或改写算法。网络异常通过分步传输重试处理。
