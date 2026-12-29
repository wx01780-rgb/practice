# 制造信息服务主动异常恢复 · v1.2

[仓库](https://github.com/wx01780-rgb/practice) · [独立分支](https://github.com/wx01780-rgb/practice/tree/experiment/proactive-service-recovery-rl) · [预登记](configs/base.json)

基准为远端 main 已发布的 `027cca549082794c2fa82c33e80d847b144a945d`。旧实验已冻结。此目录独立实现合成仿真，只使用 CPU。训练种子 11，验证和测试按轨迹配对。主指标为每回合未折扣总损失，越低越好。

监督训练预先固定 400 回合以控制内存。完整 12 步、16 样本滚动基线覆盖全测试集。所有模型只用验证集定型。固定 10 条验证轨迹比较每 5000 步检查点，最低均值优先，同分取早。另对末尾与入选模型运行 50 条验证。单训练种子不估计跨训练不确定性。
