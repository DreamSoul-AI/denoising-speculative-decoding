# 研究方法 Research Method 去噪推测解码

更新日期：2026年11月28日。本文维护两条探索性研究路线及待定接口，区分已确认设计与尚未解决的问题。两条线尚未实现或验证，不替代既有 input 四臂基线，不自动授权新实验。EMA／Holt／Kalman 的通用递推继续维护在各自算法说明，候选表示、mask 映射、树选择与 verification 的研究方案归本文。

## 第一条线：Dirichlet soft 分支与待定树接口

2026年11月28日讨论方案。已 verify 并正式保留的标签仍为 hard token，$z_t=E(y_t)$ 不改成概率均值。第一条线探索的是尚未验证的候选部分：以多个随机 soft 表示保留分支，再研究怎样继续外探、选树和接回 hard 验证。它不等同于“用 soft 观测替换所有正式 z”，也不同于第二条线仅改变附属 mask 的平滑空间。

### 从 logits 采样多个 soft 子节点

给定父节点前向输出的 logits $\ell_n$，先定义基准分布，再采样多个概率向量：

$$q_n=\operatorname{softmax}(\ell_n/T),\qquad a_n=\kappa q_n,$$

$$p_n^{(b)}\sim\operatorname{Dirichlet}(a_n),\qquad s_n^{(b)}=\sum_v p_n^{(b)}(v)E(v).$$

n 表示父节点，b 表示不同采样孩子。每个孩子保留父节点、目标位置、采样概率向量或可恢复记录，以及自身 soft embedding；之后如何保留、融合或分配附属 mask 尚未确定。重复采样得到多个孩子，而不是把所有样本再次平均成一个节点。

T 控制基准分布的温度，κ 是总浓度；$\mathbb E[p_n^{(b)}]=q_n$，$\operatorname{Var}(p_n^{(b)}(v))=q_n(v)(1-q_n(v))/(\kappa+1)$。κ 大时分支接近均值，κ 趋近零时样本趋向单纯形顶点。先以 T=1、κ 和分支数为可研究参数，不预设最优数值或收益。直接使用 $a_v=c\exp(\ell_v/T)$ 会把 logits 的共同平移混入总浓度，采用归一化 q 后单独控制 κ，可避免这个参数混淆。[Dirichlet 定义与矩](https://github.com/pytorch/pytorch/blob/main/torch/distributions/dirichlet.py)

Dirichlet 在选定支持集上要求浓度为正。若使用 top-k／top-p 截断，应在保留支持上归一化再采样，并记录被删概率质量；这属于后续数值与预算设计，尚未选定。模型概率中心与人为浓度分别记录，不能把 κ 当成模型已经估计出的不确定性。

### soft 候选与附属 mask 是两种角色

| **对象** | **当前含义** | **能否直接作为正式标签** |
| --- | --- | --- |
| 已验证 hard 节点 | 正式生成路径上的 token ID 与 E(ID) | 能，按原提交时序更新状态 |
| soft 候选节点 s | 对未验证未来位置的一次随机概率混合，携带分支身份 | 不能，无唯一已验证 ID |
| 附属 mask m | 用于继续探测未来位置的占位向量，由平滑状态等规则产生 | 不能，它本身不是正式 token |

原 ESP 是 hard 候选与其附属 soft 槽共同占 block；第一条线把未验证候选也变为 soft 后，不能仅把所有位置改成“同一种 soft”。soft 候选携带当前分支的预测信息，mask 携带探测／历史平滑信息。二者如何组合，正是需要新定义的接口。

### 接下来必须解决的三个问题

1. **怎样选择树**：Dirichlet 样本概率向量、其分布密度和模型对 hard token 的概率不是同一个量。不能直接沿用 hard 路径 token 概率乘积，或把 Dirichlet 密度当成语言模型路径概率。需定义提案评分、保留分支、预算和去重规则。
2. **怎样结合 soft 与 mask**：可以研究保留两种角色及原槽预算，或让分支观测与平滑 mask 在明确空间／位置上融合。是否融合、融合公式、权重／协方差、状态共享均未定；不把此前讨论的额外 Kalman 观测融合直接写成已选算法。第一条线不是简单取消所有 mask，也不是已完成兼容原 ESP。
3. **怎样 verify**：soft 前缀下的 logits 对应混合 embedding 上下文，不自动等于某条 hard 路径的条件分布。若继续采用原 ESP hard 验证，需先定义 soft 分支如何产生具体 token 路径，再在 hard 上下文中验证；soft 前向的 KV 不能未经检查直接作为 hard 路径缓存保留。具体硬化时机、验证调用与 cache 处理下一步讨论，当前不声称无损保证。

当前只确定 Dirichlet 分叉作为提案表示，尚未定义完整 soft-tree decoder。第一条线与第二条线分别记录，不把前者的树变化套入后者“保持主树不变”的合同；新实验授权、实现和验证另行确定。

## 第一条线的收紧候选：hard tree 加随机 soft mask

2026年11月28日后续候选，先记录、后讨论，不作为已决定实现。前文“把正常候选节点变成 soft”的方案保留为探索历史；本节收紧到保留原 ESP hard tree，仅在附属 soft mask 上增加随机方向。Dirichlet 的角色从 soft 候选分叉转为 mask 提案多样性，不能把两种用途混为一谈。

### 保留的验证边界

正常候选节点仍使用具体 token ID 对应的 hard embedding。hard 节点只能看正式前缀和本分支 hard 祖先，不能让 soft 槽进入其验证上下文。soft mask 只影响后续候选提案；候选继续由公共 hard 前向验证。这里只保留验证机制的接口，不因接口兼容而声称收益或采样分布保证已验证。

### 待讨论的最小构造：平滑中心加零均值 soft 偏移

对同一目标位置、同一分支条件，M 是 input 空间的平滑 mask 中心，q 是位置对齐的 probe 提案分布，E 是 input embedding 表。采样并构造：

$$p^{(b)}\sim\operatorname{Dirichlet}(\kappa q),\qquad \bar e=\sum_vq_vE(v),$$

$$\delta^{(b)}=\sum_vp_v^{(b)}E(v)-\bar e,\qquad m^{(b)}=M+\gamma\delta^{(b)}.$$

条件于 M、q，$\mathbb E[m^{(b)}]=M$。平滑中心与随机探索分开：γ 调 embedding 扰动尺度，κ 调概率样本集中程度；先不叠加显式 M+hV 外推或额外 Kalman 观测融合。扰动后向量不保证仍在 token embedding 凸包中，均值不偏也不意味着模型输出无偏或接受量提高。

同一目标位置的多次采样与不同深度槽是不同维度，不能用两个未来深度替代同位置的两次随机探索。q 的具体来源、跨轮／位置对齐、采样如何占用附属槽、分支选择和固定总 block 预算仍未决定。新 mask 不重算已经生成的旧候选和旧 logits。

该构造只作为研究候选记录。前面的 Dirichlet soft-tree 方案尚未补齐 hard 验证接口；本节通过保留 hard 主树避免直接验证 soft 节点，但没有因此自动解决探索预算和选树问题。

### 与启森的仿射校准对齐时序

启森的仿射校准改变**下一轮选哪些 hard 候选**。我们的 input EMA／Holt 改变**下一次前向填什么 mask**。

设本轮前向在某个位置填入 mask $m$ 并得到 $h_{\mathrm{probe}}$。验证后，前一个 hard 节点的输出确定该位置的正式 token $b$。仿射校准和 input EMA／Holt 都使用这个刚确定的 $b$，作用于下一轮解码的两个环节。

- **构建下一轮候选树**。仿射校准用本轮实际填入的 $m$ 计算 $E(b)-m$，通过离线拟合并冻结的 $K$ 修正已经算出的 probe hidden，即 $h_{\mathrm{corr}}=h_{\mathrm{probe}}+[E(b)-m;1]K$。修正后的 hidden 经原输出头得到以 $b$ 为根的候选分布。原构树流程按这份分布选择具体 token ID，作为下一轮待验证的 hard 候选。拟合标签是下一轮实际输入 $b$ 时取得的同位置 hard hidden 与原 probe hidden 的差。
- **填充下一次前向的探测槽**。EMA／Holt 按正式提交顺序将 $E(b)$ 纳入状态更新，得到新的 $M$。下一次完整前向的附属槽使用这个新 $M$。Holt 的趋势 $V$ 参与状态更新，槽仍读 $M$。

两步可以作为独立开关记录，分别控制下轮的候选分布与探测槽向量。开启平滑后，实际填入的 $m$ 及其 probe hidden 都可能随之变化，冻结的 $K$ 能否迁移到这种输入分布、组合是否有额外收益，仍待验证。已有仿射校准对照见[前沿校准运行记录](<记录 Records/运行记录 Run Record/2026-11-20 六十分钟前沿校准研究.md>)。

## 第二条线：output hidden 平滑后映回 input mask

2026年11月28日讨论方案，尚未实现或验证；独立于前文已定义的 input 四臂，不自动扩大实验范围。本节替代“外推 hidden 后直接生成 hard 候选”的早期解释：当前选定用途是计算附属 mask，不接管主树的 hard 节点。

### 目标：平滑发生在 output hidden 空间

保留原 ESP 的 hard 候选树、构树规则、槽位归属、树 attention、position ID、验证和缓存处理。只改变已有 soft 探测槽的输入向量如何产生。这里 output hidden 指模型原输出头接收的最终表示；不更新模型或输出头权重。

设 $h^{(j)}$ 是依原槽位关系取得的 mask output hidden，j 只标记原有槽位／深度通道。用 EMA／Holt／Kalman 在该 hidden 空间维护水平状态，记平滑结果为 $M^{\mathrm{out},(j)}$；需要趋势或协方差时再维护对应 V、P。不同槽是否共享状态及跨轮怎样对齐样本仍需在实现前细化，槽编号本身不触发额外递推，也不默认采用 $M+jV$ 的无限外推。

这份 hidden 是模型对 soft 探测槽的反馈，不因为同轮 hard 路径通过验证，就变成真实 token 的无噪声 hidden 标签。暂不增加“历史平滑预测＋额外局部观测”的第二次融合，不同时把同源 hidden 和其概率当作独立观测。

### 映回原 input 槽：head 后求 soft embedding

保留一条明确的候选映射，逐个处理所需的 output mask 向量：

$$q^{(j)}=\operatorname{softmax}\!\left(\operatorname{LMHead}(M^{\mathrm{out},(j)})\right),$$

$$m^{\mathrm{in},(j)}=\sum_{v\in\mathcal V}q^{(j)}(v)E(v).$$

E 是原模型 input embedding 表。q 是词表分布，映射结果是一个 soft input 向量，不取 argmax，也不选 hard token 来代替这个槽。每个向量按原 ESP 的槽位归属填回对应槽，不新增槽或更改 position ID。多个不同的 output mask 分别映射；若复用完全相同向量且 head 条件相同，得到的分布也相同，不能声称 head 自己产生深度差异。

这里 head 的再次调用只用于 output mask→概率→input soft mask，不直接替换公共 hard 候选树。它不是整个模型的第二次前向，也不是新候选当场完成 verification。概率加权映射通常有信息损失，不是 Transformer 的精确逆运算。另一候选是直接 latent 映射 $m^{\mathrm{in},(j)}=g(M^{\mathrm{out},(j)})$；g 的形式、校准与数值条件尚未决定，不预设已有可靠 inverse。

### 一轮到下一轮的时序

1. 本轮输入既有 hard 候选和 soft 槽，正常执行模型 forward；模型原输出头产生本轮 logits。
2. 本轮 verification 确定最终保留路径，再按原 ESP 规则选择保留／使用的槽位反馈，不把拒绝分支记成已验证的实际轨迹。
3. 在 output hidden 空间更新或读出 mask 状态，通过上面的映射得到下一次填槽所用的 soft input 向量。
4. 下一轮的 hard 树仍由 ESP 公共构树逻辑准备；已有候选分布如何复用沿用原调度。状态变化不追溯重算旧 logits、候选或 hidden。
5. 把 hard 树与对应新 soft 槽放入下一轮模型前向，下一轮才验证该轮 hard 候选，同时产生后续探测反馈。

同一次完整模型前向含正常 head 调用，准备后续 mask 时可另外调用原 head 处理平滑向量。两次 head 的对象与用途不同，不能误记为两次完整模型调用。计算能执行不等于接受量有收益；当前只确定平滑空间、映回方式和公共树边界。

### 与第一条线的关系

第二条线先在 hidden 空间平滑，再映回原 input mask，保持 hard 主树。第一条线在未验证候选部分引入 Dirichlet soft 分支，树选择及其与 mask、verification 的接续尚待定义。两条线改变的对象不同，不混作同一算法。
