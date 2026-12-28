# MECH01 复现与版本索引

[完整报告](../../MECH01_REPORT.md) · [原始回放](../../runs/MECH01/replay) · [匹配评估](../../runs/MECH01/matched) · [交叉部署和消融](../../runs/MECH01/diagnostics) · [新增权重和训练日志](../../runs/MECH01/models)

在仓库根目录运行。使用 Python 3.12 和根目录 requirements.txt，原运行平台为 Windows CPU，PyTorch 2.8.0+cpu，NumPy 2.3.5。不要使用 Python 优化模式。独立全流程复现命令为 **python -m mech01.reproduce**。新输出写入带时间戳的 runs 和 reports 子目录，复用原 FV01 权重，依次执行测试、固定动作回放、零反馈训练、评估、消融、统计及 CSV 比对。数值库和平台变化可能造成采样差异。原始运行已分步执行，评估另行复跑，未按效果选择训练结果。

仅检查现有记录和重建统计、图表时执行以下命令。后面三条会重建对应诊断表、统计和图表。

```sh
python -m mech01.audit
python -m unittest discover -s tests -v
python -m mech01.check replay matched diagnostics
python -m mech01.stats
python -m mech01.figures
```

## 审计路径

|阶段及提交|运行命令或内容|产物|
|---|---|---|
|任务书 269d679|公开任务书|docs/MECH01_CORE_MECHANISM_TASKBOOK.md|
|A 43c7880|audit 与 unittest|[干预审计](AUDIT.md)|
|预注册 8db75a3|冻结源码、权重、配置与配对统计方法|[种子清单和哈希](../../configs/MECH01.json)、[方案](PROTOCOL.md)|
|B 21ed481|python -m mech01.run replay|[固定动作](REPLAY.md)|
|C a3e7d68|依次执行 python -m mech01.run 的 map0、pa0、matched 子命令|[同条件策略](MATCHED.md)|
|D 689b1a1|依次执行 input、guide、diagnostics 子命令|[交叉部署与消融](DIAGNOSTICS.md)|
|E 当前报告版本|stats 与 figures，git log -1 查看 SHA|[统计](summary.csv)、[差值](contrasts.csv)、[逐组差值](scenario_effects.csv)|

每阶段使用相同 FV01 协议。MECH01 注册文件 SHA256 为 a3f39a2381c628598b7b279e591cf88989390b8dab6c0fb3035bbe51e2131d20。基线 027cca549082794c2fa82c33e80d847b144a945d，运行与评估代码哈希在预注册中逐项固定。

## 读取数据

每个场景的 .json.gz 可用 Python 的 json.load(gzip.open(path)) 读取。conditions 下 full、half、off 分别是 g=1、0.5、0。每个条件的 reference 单独生成，results 下按策略存放 CFL 和 40 步 trace。每步的 k 为动作，output 为十项服务产出，remain、generated、pending 为分配后原任务余量、新任务和期末积压，load、cap、overload、spare_after_pending 按计算节点排列。相邻行构成下一时刻产出观测，最后一步无后继。单独的交叉部署后缀 cross 表示使用另一反馈条件训练的权重。

summary 按 group 区分回放和重新决策。contrasts 中正值、平局、负值一律按列名指示的方向计数。adv 为对照减 PA，interaction 为全减零优势，fixed 与 matched 为指定环境 CFL 之差，cross-minus-matched 为交叉减匹配，消融增益为关闭减开启。lo、hi 为配对重采样区间，trim5 删去两端各五个值，loo_min 与 loo_max 为逐一删除后的均值范围。source_actions 的步号从零开始，−1 表示未分化。

## 公开检查

仅增加本次通用实验任务书、代码、配置、合成训练记录、合成轨迹、模型和分析。未修改 FV01、R17 或其他已跟踪文件。检查范围包括 Git 新增路径、逐项摘要、源码、模型归档元数据及解压 JSON。内部文件、个人标识、原始工程记录、论文全文与本机复跑副本均排除。
