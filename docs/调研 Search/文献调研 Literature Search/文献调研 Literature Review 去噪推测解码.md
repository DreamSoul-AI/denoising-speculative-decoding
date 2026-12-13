**去噪推测解码 文献调研**
更新于2026年12月13日。第六章补读写入前信息源。第一至五章保留2026年10月31日的调研范围与当时的阅读限制。

机制实现见 [通用调研](<../通用调研 General Search/通用调研 General Research 去噪推测解码.md>)，待检验主张见 [研究计划](<../../计划 Plans/研究计划 Research Plan/README.md>)。

# 一、问题与检索边界
要比较的问题是：不训练额外起草器时，同一目标模型怎样提出多个 token，以及什么证据能把接受效率、正确性和速度分开。

已读材料限于 ESP v2 的指定章节，以及 Leviathan、Chen、Medusa 的摘要级阅读，EAGLE、PLD、Spec-Bench 的公开 README。没有做新的引文追踪，也没有把“未核验到作者代码”写成“作者从未开源”。

# 二、按起草来源比较
| **工作** | **实际阅读** | **候选从哪来** | **和本项目的关系** |
| --- | --- | --- | --- |
| [Leviathan 等 v2](https://arxiv.org/abs/2211.17192v2) | 2023年5月18日版本，摘要与版本核对，未重证采样论证 | 较小辅助模型起草，目标模型验证 | 分布保持是对照概念。本仓 T0 门不代替该论证 |
| [Chen 等 v1](https://arxiv.org/abs/2302.01318v1) | 2023年2月2日版本，摘要 | 修正拒绝采样 | 与本仓 argmax 自检范围不同 |
| [Medusa v3](https://arxiv.org/abs/2401.10774v3) | 2024年6月14日版本，摘要和两种训练范围 | 额外预测头，再作树验证 | 需要训练。本仓未集成 |
| [EAGLE 官方 README](https://github.com/SafeAILab/EAGLE#readme) | 滚动页面，未固定 commit，未运行 | 特征外推，带专门模型 | 不能把本仓 EMA 称为 EAGLE |
| [PLD 原作者项目](https://github.com/apoorvumang/prompt-lookup-decoding#readme) | 滚动 README，未运行 notebook | 从上下文检索 n-gram | 免训练、无神经起草器的对照，本仓未实现 |
| [ESP v2](https://arxiv.org/html/2603.17942v2) | 2026年5月28日，读了 §2/3、Algorithm 1、Table 1 与 G.2 的定位，未重证附录 | 同一模型的 embedding mask 与树验证 | 最近的方法基线。本仓实现不是作者官方代码 |

树、链、静态预算和动态预算是组织方式，不是另一篇方法的身份。T0 与随机采样是验证方式，论文里的速度数字不能直接当作本仓测量。

# 三、ESP 的主张和本仓能核对的部分
论文主张用 prompt embedding 均值初始化 mask，并以新 token 更新；候选按累计概率成树，剪枝连续重复 token。Table 1 给出特定设置下的 τ。正文、表和附录里的输出长度与硬件需要按实验分别对齐，不能拼成一个合同。

本仓能核对的是自己的非官方实现和已归档运行，不是作者当时的输入模板、权重和聚合权重。8B 独立复验的数字在运行记录，论文目标没有达到。第三方 HF 树 `ad76f8da29f3bfc7faa20488193c6aa83a9f708c` 保留在源码中的 upstream 目录，许可状态未确认，不能称为作者官方实现。

# 四、和 10 月 31 日问题的缺口
会议背景把下一步放在 trajectory 预测与 verify observation 的联合。已读文献没有给这个联合更新提供可直接照搬的状态方程。EAGLE 的特征外推需要专门模型，ESP 的均值更新只使用已提交 embedding，Leviathan/Chen 的论证针对辅助模型或拒绝采样。

因此，联合更新的公式不能从这些论文的名称推出来。长距离外推、中间层校正、diffusion 或 flow matching 也没有在本次阅读中成为已验证路线。它们留在研究计划的后续探索，不进入当前文献结论。

# 五、未读范围
未全文重读上述论文的附录和实验节。未固定 EAGLE、PLD、Spec-Bench 的 commit。未重新检索 2026年10月21日之后的新工作。作者公开代码的历史核查已经停止，本次不恢复。

# 六、写入前可用的训练自由线索

2026年12月13日补读。问题限定为单槽树已完成验证、下一次读取占位之前，还有什么现成信息可以和固定 K 并列比较。沿论文标题、方法名和作者公开实现的更新入口定向核对。方法判断依据正文和标出的代码段，未复现实验，也未按引用量排名。筛选条件为实际前缀可用、不增加目标前向、能与已提交历史对照。相同调用次数仍可能增加模型查询行。

| **一手证据与阅读范围** | **何时取得什么** | **与现有一步检验的关系** |
| --- | --- | --- |
| Luo 等，[Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling](https://aclanthology.org/2025.acl-long.338/)。[v3 §3.1–3.3](https://arxiv.org/html/2408.08696v3#S3.SS3)，2025年5月25日。[作者代码 1b4c05c](https://github.com/Luowaterbi/TokenRecycling/blob/1b4c05cc642d111f12c61d4a99950d737121d9fe/evaluation/inference_recycling.py#L86-L137) | 验证树每个输入词都有一个后继分布。保留路径和终止判断后，示例实现以整树输入 ID 和每行前八词更新邻接表，下一轮从新根查表扩树 | 只取未选子行的输入 ID 与第一名，检验未提交分支有无独立信息。复用已有行仍要读取分数和归约。原文有热启动和多层扩展，同词并行写入也未保证最后一次覆盖，本项目单请求冷表另定顺序 |
| Oliaro 等，[SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications，v3 §3](https://arxiv.org/html/2411.04975v3#S3)，2025年10月7日 | 在已提交前缀上查后缀树。全局树来自以往输出，请求树来自本次提示与已生成部分，按出现次数和后继路径扩展 | 可用已确认 ID、词串与计数，无需未选行。跨请求库需要事前获准且与开发题隔离的历史。本批只保留本请求最近后继作反方，不复现多长度建树与选树 |
| Fu 等，[Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://proceedings.mlr.press/v235/fu24a.html)。[v1 图 1 与 §3](https://arxiv.org/html/2402.02057v1#S3)，2024年2月3日。[作者代码 eed010d](https://github.com/hao-ai-lab/LookaheadDecoding/blob/eed010da9c7b1867912675d480feec5629e0c2d0/lade/decoding.py#L1072-L1116) | 前瞻分支把固定窗口中跨次 Jacobi 迭代的候选词串写入池，已知末词查池后由验证分支检查。更新用前瞻行及窗口历史，校验另用验证行 | 两支可合用一次前向，但仍须前瞻查询行、位置及独立注意力布局。旧树没有这个窗口，不能以兄弟硬行替代 |

**筛选结果。** 选择第一项的未选子行来源做归档检验。它不要求把已提交 embedding 再外推一步，不对已确认的硬行分布做趋势计算，也不依赖拒稿词与正式替代的差。后两项分别约束重复历史解释和现有树的实物边界。三篇论文均未验证把这种信息写回本项目的下一次 mask。[本项目假设、时序和停止门](<../../计划 Plans/研究计划 Research Plan/一步 mask 与因果观测.md#未选硬子行的同词后继>)
