# Input M-only 四臂接入

基于 `dev` 的 `45d95536c138b541805098562ca1a19436e5bae0`，隔离工作分支将共享 M 探测接入原 ESP 贪心验证。生成源码为 `fbcfcca71311edc013c00d5d9d3622030a76920b`，历史输入轨迹的距离外推继续由原方法入口提供。

- `spec.method=input_m_only` 由 mask registry 选择，`spec.m_only.arm` 接收 E0、EK、H1、HK。形状和配置在输入边界检查，Kalman 协方差使用 float64，M/V 使用 float32，实际槽位写入按模型 dtype 转换。
- EK 为每维标量方差，HK 保存每维对称 2×2 的三个独立项。两个固定权重臂省去协方差。所有槽统一读取 M，趋势通过预测参与下一次 M 更新。
- 公共循环继续在 prefill 与 EOS／预算裁剪后派发正式提交，保持 hard 候选、树注意力、验证与 KV 复用。Study 在真实前向检查槽位填入、轮次前累计提交和实际调用数。
- 有界离线 CPU 回归覆盖逐维方程、β 等价、共享读出、顺序初始化、裁剪与拒绝树路径，并覆盖历史轨迹和审计调用。164 个用例通过，改动文件 Ruff 通过。实际 GPU 回执见 [Input M-only 四臂 CUDA 开发对照](<../运行记录 Run Record/2026-11-29 Input M-only 四臂 CUDA 开发对照.md>)。

同日扩展 EK 的 `p0: steady` 受控诊断与 `tail_half_mean` 初始化。前者用闭式标量 Riccati 后验设置每维 P0，后者只从同一 hard prompt 后半段求 M0。Study 增加冻结确认标识与实测验证块位置统计，独立 AR 单独取证。当前源码的有界 CPU 回归168项通过。

另一项受控消融增加 E0 的 `round_weighting: last`，复用现有 `masks_for_tree` 在确有下一块时应用上一轮保留观测的总权重。原 E0 的逐 token 路径及解码器均保持原入口。研究运行器为两臂首个合格轮保存 FP32 M 与实际模型精度的共享槽值，另记录实际带后继块的多提交轮数。有界 CPU 回归173项通过，含同前缀手算、prefill／单枚精确回归、拒绝 draft、保留 bonus、EOS／预算停止与实际调用数。

幅度消融增加 E0 的 `probe_norm: prompt_median`。策略保留原逐 token 状态，并记录每题从 hard prompt 计算的目标范数。仅填充 probe 时读取缩放后的向量。开发运行保存首个 FP32 状态、读出向量和实际 BF16 槽位，核对每次前向输入。176项定向 CPU 用例通过。

方向消融使用 E0 的 `probe_direction: last_visible`。策略同步保留最近正式可见 embedding，复用幅度标定的向量缩放，对探测插槽投影但不写回 M。逐块检查参考 embedding 与实际 prompt 末行或 hard root 相同，保存最初两个探测的几何见证。179项定向 CPU 用例通过。
