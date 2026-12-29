# 制造信息服务主动异常恢复 · v1.2

[仓库](https://github.com/wx01780-rgb/practice) · [独立分支](https://github.com/wx01780-rgb/practice/tree/experiment/proactive-service-recovery-rl) · [预登记](configs/base.json)

基准为远端 main 已发布的 `027cca549082794c2fa82c33e80d847b144a945d`。旧实验已冻结。此目录独立实现合成仿真，只使用 CPU。训练种子 11，验证和测试按轨迹配对。主指标为每回合未折扣总损失，越低越好。

监督训练预先固定 400 回合以控制内存。完整 12 步、16 样本滚动基线覆盖全测试集。所有模型只用验证集定型。固定 10 条验证轨迹比较每 5000 步检查点，最低均值优先，同分取早。另对末尾与入选模型运行 50 条验证。单训练种子不估计跨训练不确定性。

## 实测结论

种子 11 完成独立 5000 步排错及正式 50000 步训练。正式运行含验证用时 639.30 秒。选中 [30000 步权重](outputs/checkpoints/rp11_30000.zip)，保留 [50000 步权重](outputs/checkpoints/rp11_50000.zip) 和其他所有检查点。200 条主测试平均未折扣损失，历史贪心 1610.79，被动恢复 2050.41，RecurrentPPO 2064.21。模型没有达到改善目标，按预登记停止。另完成 400 条迁移工况测试。

![主测试结果](outputs/figures/comparison.png)

下载后可直接打开[同步回放](outputs/replay/index.html)。安装依赖并设置下方环境变量后，运行 `& $py -m recovery_rl.verify` 可核对 12 份模型、600 条轨迹和 5400 份回合日志。此命令已在本机验证。

## 复现实验

[实验结论](outputs/report.md) · [计算口径](METHODS.md) · [离线回放](outputs/replay/index.html) · [配对统计](outputs/results/pairs.csv) · [检查点与哈希](outputs/manifests/models.json)

回放可下载后直接在新版 Edge 或 Chrome 中打开。页面内嵌实际执行记录，不访问服务器。GitHub 网页中的 HTML 仅显示源码。完整模型在 Git LFS 中，下载源代码压缩包时需核对模型的 SHA256 和大小。

本项目在 Windows、Python 3.12.14、PyTorch 2.8.0+cpu 上实际执行。依赖文件来自独立虚拟环境的 pip freeze。以下命令在本目录运行。复现实验请用空的输出目录，保留已发布数据。可在单独副本中创建工作目录，通过 PYTHONPATH 指向源码并复制 configs 文件夹。运行程序会阻止覆盖已完成的训练。

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.venv/Scripts/python.exe'
& $py -m pytest -q
& $py -m recovery_rl.development
& $py -m recovery_rl.evaluate audit
& $py -m recovery_rl.train smoke
& $py -m recovery_rl.train formal
& $py -m recovery_rl.diagnosis
& $py -m recovery_rl.locked lock
& $py -m recovery_rl.locked test
& $py -m recovery_rl.statistics
& $py -m recovery_rl.locked extra
& $py -m recovery_rl.visualize
& $py -m recovery_rl.replay
```

以上为本次实跑的模块入口。运行前需准备 Python 3.12 和独立环境。本机实际使用 Python 解释器执行 `-m venv .venv`，再执行以下安装命令。锁定版本也可查 [requirements.lock.txt](requirements.lock.txt)。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu --no-deps
& $py -m pip install -r requirements.txt
& $py -m pip check
```

仅查看结果无需训练。仅重画曲线需要已发布的 CSV。重建事件回放时需要本地逐秒数据。若使用已发布模型而没有本地逐秒数据，在单独副本中保留 configs、src、outputs/checkpoints 及 outputs/manifests，使用空的 outputs/results 和 outputs/raw，按顺序运行 locked test、statistics、locked extra、visualize、replay。已有完整逐回合 CSV 时测试入口校验后跳过相应组，防止重复测试。

模型选择在测试开始前写入 [lock.json](outputs/manifests/lock.json)。跨机器的耗时、压缩字节和浮点计算可能有差异。保存模型中的相对路径、完整哈希和运行种子以本次交付为准。TensorBoard 日志和 CSV 在 outputs/logs 中，正式模型和冒烟模型按文件名前缀区分。冒烟模型不参加比较。

## 发布核验

[GitHub 仓库](https://github.com/wx01780-rgb/practice) · [专属分支](https://github.com/wx01780-rgb/practice/tree/experiment/proactive-service-recovery-rl) · [全部提交](https://github.com/wx01780-rgb/practice/commits/experiment/proactive-service-recovery-rl)

远端 main 基准为 `027cca549082794c2fa82c33e80d847b144a945d`。旧工作区已原地冻结，没有活动训练任务，历史权重和日志留在旧目录。以下阶段已显式推送至 `experiment/proactive-service-recovery-rl`，逐次核实远端提交一致。其余既有远端分支未变更。本次仅提交 manufacturing_service_recovery_rl 目录。文档交付提交号可在分支历史中查看。

|里程碑|核对通过的远端提交|
|---|---|
|R0 配置与预算|[`68c3d6c0eee2e8a624fcdf83a0d12b73f6f5cfb1`](https://github.com/wx01780-rgb/practice/commit/68c3d6c0eee2e8a624fcdf83a0d12b73f6f5cfb1)|
|A 环境与开发审计|[`af17f19744fff6f0ae07a5685118844d5fe76236`](https://github.com/wx01780-rgb/practice/commit/af17f19744fff6f0ae07a5685118844d5fe76236)|
|B 强基线与预测器|[`12244361f440cc3453bc07bead6467ed1c690be0`](https://github.com/wx01780-rgb/practice/commit/12244361f440cc3453bc07bead6467ed1c690be0)|
|C 训练、诊断与锁定|[`5cdf8df5e609168244056ace924babb609ce9fad`](https://github.com/wx01780-rgb/practice/commit/5cdf8df5e609168244056ace924babb609ce9fad)|
|D 逐回合测试及配对统计|[`db2e39042846cda4944c46e93bef32e96f9f2000`](https://github.com/wx01780-rgb/practice/commit/db2e39042846cda4944c46e93bef32e96f9f2000)|
|E 图表、回放与核验|[`88927a837bad4b1b79cc24d9a42bfbc6024df08b`](https://github.com/wx01780-rgb/practice/commit/88927a837bad4b1b79cc24d9a42bfbc6024df08b)|
