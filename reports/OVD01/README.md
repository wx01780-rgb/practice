# OVD01 复核入口

[结论与判据](../../OVD01_REPORT.md) · [预登记](../../configs/OVD01.json) · [逐场景基线](replay.csv) · [执行与哈希](MANIFEST.md)

在 ovd01-diagnosis 分支根目录使用 FV02 的 Python 3.12、numpy 2.3.5 和 torch 2.8.0+cpu，禁止使用关闭断言的优化模式。全流程和已有记录复核都写入新的 reports/OVD01-verify-* 目录，不碰历史数据。全过程不进行训练。

```sh
python -m ovd01.reproduce
python -m ovd01.reproduce --from-records
```

第一条从头重建旧策略轨迹、两类事后标签、在线排序、测试、统计和案例。第二条从头重放旧策略，复用已保存的 labels 和 online 两组记录，运行测试并重建分析。最终逐项比对 CSV、SVG 与解压后的 JSON 内容。不同数值库可能产生微小浮点差异。按阶段单独运行时请先设置环境变量 OVD_DIR 为新输出目录。正式执行顺序如下。

```sh
python -m ovd01.core
python -m ovd01.labels 7
python -m ovd01.online 4
python -m unittest discover -s tests -p test_ovd01.py -v
python -m ovd01.analysis
python -m ovd01.statistics
python -m ovd01.cases
python -m ovd01.figures
```

数字 7 和 4 为按场景分工的进程数，不改变排序。旧轨迹复现是先决条件。在线入口以当前快照单独推演，离线入口以真实场景计算标签。两者在 analysis 阶段才以种子、步号和动作类合并。

## 文件与字段

|文件|内容|
|---|---|
|[states.json.gz](states.json.gz)|40 个场景。states 含步首状态、真实动作、parts 原始网络分数和步后状态，外生序列只用于审计和离线计算。reference_y 是正常参考。|
|[labels](labels)|每个种子一份，按 t、候选顺序保存 fixed 和 closed 两种完整 CFL、从替换步起的动作及末端产出序列。两个标签共享 states 中替换前的产出前缀和参考分母。|
|[online](online)|每个种子一份，保存各 t 下的原动作和实时信息约束的候选预测。所有 gzip 文件均为 UTF-8 JSON。|
|[state_actions.csv](state_actions.csv)|19200 行。唯一键 seed、t、canonical_k。original_k 为原 24 编码，original_class 为其代表，canonical_k 为候选代表，alias 为另一等价编码。rep 和 alias 分列 Actor 和、实际扣分、最终分数和概率。raw 是原三步未缩放的折扣分量，input 为真实 float32 输入。L、regret、optimal 分标签记录。cost、top、tie、pick 按预测法展开。|
|[state_summary.csv](state_summary.csv)|1600 个状态。记录阶段、原选择、两类标签最优值与代表动作、改善空间、错误分类和三个可行集合的最优动作及损失。若多个候选均最优，选最小代表展示，不否认其他最优解。|
|[state_scores.csv](state_scores.csv)|41600 行，每状态 × 13 种排序 × 2 种标签。selected 为预测选择，gain 是原选择的 CFL 减所选 CFL，regret 是所选减同状态最低 CFL。hit 表示选中事后最优集合中的动作，overlap 表示两个最优集合有交集，worst_tie 为预测平分集合中最差的事后差值。|
|[ranking.csv](ranking.csv)、[by_scene.csv](by_scene.csv)|所有阶段、全部状态及可改善子集的排序结果，及不分阶段的场景均值。rho 为 Spearman，direction 为去除任一方平分的动作对方向一致率。常量不赋零相关，以 nan 标识无可比值。计数是原始状态或动作对数量，率和区间先按场景汇总。pooled_direction 是合并动作对的辅助值。|
|[paired.csv](paired.csv)|baseline 差值减 alternative 差值，越正表示替代条件更接近标签最优。positive、tied、negative 是配对场景均值方向的数量。|
|[phase_summary.csv](phase_summary.csv)|各阶段可改善状态数及改映射、改释放、同时修改三个集合的比较。正数计数可重叠。集合 *_gain_mean 和 *_best_mean 为所有可改善状态的原始描述均值，包含该集合没有改善的状态。每个候选和每个集合都保留未来生成工作、计算积压和库存变化标记。|
|[cases.csv](cases.csv)、[case_traces.json.gz](case_traces.json.gz)|每阶段两例，完整原始序列、替换后自适应序列和两条同动作零反馈序列。步号从 0 开始，首次分化 −1 表示全程一致。beta_f 是未乘 g 的潜在新增量，generated 为实际注入，pending 是步末积压，migration_loss 是缓冲约束前迁移折损。|

## 评分与平分

full、actor 以同类最大最终 logit 或最大 Actor 和的负值表示成本。risk 为不截断的三步原始混合分数。mix3、mix8、mix16 和 gap3、gap8、gap16 为保持同一候选、按剩余步数截断的混合成本和末端缺口。后缀 u 关闭折扣，只在 8 步使用。前缀 pa_ 表示在 8 步预测中仅固定首动作，之后由旧 PA 在预测状态重选。折扣预测分数除以折扣权重之和。原策略 logit 未作此归一化。

所有排序以低成本为好，原策略使用全 24 项精确 argmax，平分取旧编号最小者。其余条件在最小成本 1e−10 内先选原类，再选最小代表。秩对相同成本用平均秩。原策略选择与压缩后最高分一致。计算相关时分数和标签均以低为优。

共同最优指两套事后标签的最优集合相交。actor_miss 表示风险单独命中而 Actor 未命中，risk_miss 反之。joint_miss 是两者各自选择都没有命中，combination 是两者各自命中但联合排序没有命中。只在完整策略失选时归入四类。冲突另按原风险最优集合与事后最优集合完全不相交定义。
