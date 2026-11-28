# Input M-only 四臂接入

基于 `dev` 的 `45d95536c138b541805098562ca1a19436e5bae0`，隔离工作分支将共享 M 探测接入原 ESP 贪心验证。生成源码为 `fbcfcca71311edc013c00d5d9d3622030a76920b`，历史输入轨迹的距离外推继续由原方法入口提供。

- `spec.method=input_m_only` 由 mask registry 选择，`spec.m_only.arm` 接收 E0、EK、H1、HK。形状和配置在输入边界检查，Kalman 协方差使用 float64，M/V 使用 float32，实际槽位写入按模型 dtype 转换。
- EK 为每维标量方差，HK 保存每维对称 2×2 的三个独立项。两个固定权重臂省去协方差。所有槽统一读取 M，趋势通过预测参与下一次 M 更新。
- 公共循环继续在 prefill 与 EOS／预算裁剪后派发正式提交，保持 hard 候选、树注意力、验证与 KV 复用。Study 在真实前向检查槽位填入、轮次前累计提交和实际调用数。
- 有界离线 CPU 回归覆盖逐维方程、β 等价、共享读出、顺序初始化、裁剪与拒绝树路径，并覆盖历史轨迹和审计调用。164 个用例通过，改动文件 Ruff 通过。实际 GPU 回执见 [Input M-only 四臂 CUDA 开发对照](<../运行记录 Run Record/2026-11-29 Input M-only 四臂 CUDA 开发对照.md>)。
