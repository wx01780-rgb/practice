# 制造服务异常恢复实验 · FV01

在固定种子训练的 100 个新合成场景中，PA-MAPPO 的平均累计制造功能损失（CFL）为 **5.5368%**，GRAR 为 **6.2179%**。两者的配对均值差 95% 区间包含零。PA 对 GRAR 为 35 胜、1 平、64 负。该结果不能证明稳定优于贪婪方法。

[论文初稿与图表](../reports/PAPER.md) · [逐场景结果](../reports/FV01/main_paired.csv) · [压力与消融](../reports/D.md) · [参考论文对标](../reports/REFERENCE.md)

## 复现

在仓库根目录使用 Python 3.12。以下为 Windows PowerShell 命令，其他系统将解释器路径改为 .venv/bin/python。已验证环境为 Windows、Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.3.5。依赖版本见 [requirements.txt](../requirements.txt)。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/reproduce.py
```

完整流程先审计归档和运行单测，再分别从零训练两个模型，重放历史数据，执行正式、消融及压力测试，最后逐表比较。新结果写到 runs/repeat-* 和 reports/repeat-*，不覆盖 FV01。不同 CPU 或数值库可能改变随机采样轨迹，遇到不一致时保留输出并定位首个差异。仅复算统计可用以下命令。

```powershell
.venv/Scripts/python analyze.py
```

单独运行入口时先在 PowerShell 设置 `$env:EXPERIMENT="trial01"`，另设 `$env:REPORTS="reports/trial01"`，再执行 train_mappo.py、train_pa_mappo.py 及 evaluate.py。评估位置参数按 archive、history、main、rule、capacity、arrivals、duration 依次选用。已存在的实验目录受保护。不要在基线目录执行训练。

## 审查入口

- [A 基线审计](../AUDIT_R17.md)记录原始调用与哈希。原始说明和压缩副本仅有哈希随公开版提供。
- [B 历史复现](../reports/B.md)区分旧权重和同预算重训。两种规则直接计算动作，无权重文件。
- [C 预注册](../configs/registration.json)与[测试记录](../reports/C.md)固定种子和实现。参数集中在 [protocol.json](../configs/protocol.json)。
- [D 消融和压力](../reports/D.md)中无引导组复用主实验 MAPPO，纯规则单独归档。
- [E 方法与结果](../reports/PAPER.md)和[配对区间](../reports/FV01/paired.csv)仅讨论模拟结果。方法名沿用原实验标签，实现为集中式双分支联合 PPO。
- [原始目录](../runs/FV01)中每个场景一个 gzip 压缩 JSON。reference 为无故障轨迹，results 按方法存放 trace，output 最后一项为末端产出。k 的商和余数由 divmod(k,3) 解出。训练目录另存 log.csv、逐回合轨迹、actors.pt 和含 Critic、随机状态、优化器的 checkpoint.pt。
- [自动测试](../tests/test_protocol.py)检查奖励、动作、映射、守恒、故障、确定性、无未来信息、配对和原实现一致性。训练曲线与正式评估的动作选择方式不同。

本研究采用合成网络。单个训练种子无法估计训练方差。所有报告中的区间仅描述场景抽样。
