# 去噪推测解码
研究免训练多 token 起草与验证。当前保留原生 ESP 输入、候选树和硬验证，检验齐森的静态 K 输出校正何时能用更高的接受量抵消额外读出成本，并带来同质量加速。中文名称为“去噪推测解码”。仓库地址：[DreamSoul-AI/denoising-speculative-decoding](https://github.com/DreamSoul-AI/denoising-speculative-decoding)。

截至2026年10月21日的 8B 非官方 Table 1 独立复验已经完成，论文目标未复现。数字和原件在 [历史证据归位](<docs/运行记录 Run Record/2026-10-31 历史证据归位.md>)。提交 token 的验证前向 argmax 自检与独立 AR 一致率分别报告，τ 是提交数与解码调用数之比，不能据此认定实际速度收益。

已实现的 K 校正是协议 `postcommit-final-norm-v1` 的合成工程夹具，不是 2026年10月31日会议中的 trajectory 与 observation 联合更新，也不是 Kalman 滤波。160 对数据协议和真实模型收益都还没有执行。会议方法的合成测量见 [联合 mask 检查](<docs/运行记录 Run Record/2026-11-01 联合mask检查.md>)。

2026年11月20日新增来源校准研究：在外部固定的 Jason 源码快照上，使用已有 0.6B／4B 模型开展 GPU 三臂、校准类别与 thinking 对照。该结果属于来源方法验证，不改变上述本仓实现状态。该来源校准研究以实际接受量和 τ 为主。端到端速度按现行研究计划的独立计时口径判断。方案见[研究计划](<docs/计划 Plans/研究计划 Research Plan/README.md>)，实际结果与论文接受量表见[前沿校准研究](<docs/运行记录 Run Record/2026-11-20 六十分钟前沿校准研究.md>)。

当前已完成8B input/output固定八臂比较：input零阶τ=1.5030；output零阶1.2331、Kalman1.3011。output Kalman对自身零阶有正向差异，但这版固定读出下output整体落后input。条件、接受量和区间见[8B路线比较](<docs/研究记录 Research Record/2026-11-21 8B输入输出路线比较.md>)与[运行记录](<docs/运行记录 Run Record/2026-11-21 8B输入输出状态比较.md>)；4B E1保留在[首轮记录](<docs/研究记录 Research Record/2026-11-21 输入状态首轮比较.md>)。这些是历史显式外推与输出读出的结果，不是当前 M-only 四臂结果。独立 Output M 的复测、输入组合与外部残差见[输出状态与输入组合](<docs/计划 Plans/研究计划 Research Plan/输出状态与输入组合.md>)。

2026年11月29日已实现 `input_m_only` 并完成 Qwen3-4B 的16题四臂 CUDA 开发比较。EK 比 E0 多保留15个 draft、少用12次验证，HK 的 τ 与 EK 相同。固定 EK 对照后保留 prompt 均值初始化。8B 同题复核未复现 EK 的增量，E0 仍为默认参照。完整口径、T0 和数据边界见 [研究结论](<docs/研究记录 Research Record/2026-11-29 Input M-only 四臂开发结论.md>) 与 [运行记录](<docs/运行记录 Run Record/2026-11-29 Input M-only 四臂 CUDA 开发对照.md>)。算法见 [总体讨论与简图](<docs/研究记录 Research Record/2026-11-27 Input探测状态与四组方案.md>)、[EMA与Holt](<docs/算法说明 Algorithm Description/算法说明 Algorithm Description EMA与Holt.md>) 与 [Kalman](<docs/算法说明 Algorithm Description/算法说明 Algorithm Description Kalman.md>)。

# 一、文档入口
| **文档** | **维护内容** |
| --- | --- |
| [协作约定](AGENTS.md) | 资料定位、适用规范及执行边界 |
| [通用调研 General Research 去噪推测解码](<docs/调研 Search/通用调研 General Search/通用调研 General Research 去噪推测解码.md>) | 机制、方案、直接来源与当前判断 |
| [文献调研 Literature Review 去噪推测解码](<docs/调研 Search/文献调研 Literature Search/文献调研 Literature Review 去噪推测解码.md>) | 已读文献、阅读深度和与本项目的关系 |
| [架构设计 Architecture Design 去噪推测解码](<docs/架构设计 Architecture Design 去噪推测解码.md>) | 职责、状态、流程、质量目标和取舍 |
| [代码结构设计 Code Structure Design 去噪推测解码](<docs/代码结构设计 Code Structure Design 去噪推测解码.md>) | 模块责任、接口、依赖和测试镜像 |
| [研究计划 Research Plan 去噪推测解码](<docs/计划 Plans/研究计划 Research Plan/README.md>) | 研究问题、假设、对照和停止规则 |
| [开发计划 Development Plan 去噪推测解码](<docs/开发计划 Development Plan 去噪推测解码.md>) | 剩余工程、验收和待确认的来源策略 |
| [缺陷记录 Bug Report 去噪推测解码](<docs/缺陷记录 Bug Report 去噪推测解码.md>) | 尚未关闭的问题 |
| [开发记录 Development Record](<docs/开发记录 Development Record/INDEX.md>) | 代码与文档结构调整。目录见 [INDEX](<docs/开发记录 Development Record/INDEX.md>)。 |
| [运行记录 Run Record](<docs/运行记录 Run Record/INDEX.md>) | 实际执行、环境与结果。目录见 [INDEX](<docs/运行记录 Run Record/INDEX.md>)。 |

# 二、当前实现与使用边界
当前安装包为 `denoise-spec-mtp`。`spec_mtp` 与每个 `studies/<name>/` 的目标布局都是 [RPipe](https://github.com/DreamSoul-AI/RPipe) 的 `structure/` 与 `flow/` 两柱：`structure` 定义一次 Run 由什么组成，`flow` 运行阶段链。顶层只保留 `__init__.py`、`__main__.py` 和薄入口。新增机制必须先落在这两柱里；要改这条规则，先改代码结构设计。解码合同在 `structure/api/decode_api.py`。树构造、节点编辑、树注意力和解码循环在 `structure/algorithm/decode/`。mask provider、K 拟合和注册表在 `structure/algorithm/mask/`。`contracts.py`、`tree.py`、`masks.py` 与 `decode.py` 已删除，调用方导入这些真实路径。其余解码内容仍在 `data.py`、`model.py`、`audit.py`、`analysis.py`、`cli.py`，Study 顶层还有一批历史脚本。这些仍是冻结遗留，迁移分步进行。流程骨架已经在 `spec_mtp.flow` 与 `spec_mtp.structure`，不再内嵌 `src/rpipe/` 副本，也不再 `import rpipe`。`python -m spec_mtp` / `spec-mtp` 提供 `decode/audit/compare`；旧 make/launch/process 研究命令明确拒绝并提示使用 `python -m studies._shared.flow.cli`。

第三方 ESP 来源树及 `ORIGIN.json` 保留，不能把它称为作者官方实现。原始 SpecBench 数据保留于 `datasets/spec_bench/question.jsonl`。

共享 M 通过 `spec.method: input_m_only` 和 `spec.m_only.arm` 启用，臂名可选 E0、EK、H1、HK。Kalman 臂需显式给出冻结的 Q/R/P0，HK 另需趋势 Q 与 P0。当前四臂开发入口为 `python -m studies.trajectory_observation.flow.input_m_only`。旧的显式距离外推由 `input_trajectory` 继续提供。

E0 默认逐 token 更新。研究对照 `spec.m_only.round_weighting: last` 仅在存在下一探测块时，把上一轮保留观测的权重集中到末枚 token。逐次提交仍由原验证循环负责。 [研究计划](<docs/计划 Plans/研究计划 Research Plan/README.md>)。

幅度对照 `spec.m_only.probe_norm: prompt_median` 用该题 hard prompt token embedding 的 L2 范数下中位数标定所有软槽。该选项只改变固定 E0 的读出，与轮内末枚加权分开使用。

方向对照 `spec.m_only.probe_direction: last_visible` 保持固定 E0 的状态与读出范数，用最后一枚正式可见 token 的单位方向填充所有软槽。三种实验读出或加权选项分别使用。

以下片段选择旧接口的 Holt 配置。

```yaml
spec:
  method: input_trajectory
  num_masks: 1
  impl: efficient
  tree: {mode: static, branches: [14], pruning: true}
  trajectory: {kind: holt, alpha: 0.1, beta: 0.9, horizon: owner_depth}
```

`kind` 可选 `order0`、`difference`、`holt`、`kalman`、`fixed_gain`。所有新策略使用 float32 状态、prompt 均值 M 与零速度 V；历史 ESP／EMA provider 保持原行为，BF16 逐步舍入不承诺与 float32 零阶逐位相同。`difference` 可用 `anchor: last` 作锚点对照；`horizon: slot` 保留仅槽位距离的布局对照，默认真实距离为 owner 深度加槽号。Kalman 的 `q_level/q_velocity/r/p0` 为共享尺度下的 Q/R/P0 系数，默认 0.01/0.01/1/1；`fixed_gain` 使用同一组参数实际求解的稳态增益。`alpha/beta` 用于零阶／差分／Holt；Kalman 与冻结增益的修正权重由 Q/R/P0 决定，不使用这两个平滑系数。递推不读取 draft token 作为正式观测，也不组合旧的 observation／K 校正。

新统计 `acceptance_metrics` 输出裁剪后 A、C、S、`accepted_per_call` 与 `tau`；零调用比值为 null。旧 `accepted` 和深度接受计数保留裁剪前意义，旧汇总函数也保留该口径；新研究应明确读取新协议，不能混用两者。实现边界和验证证据见[输入轨迹开发记录](<docs/开发记录 Development Record/2026-11-20 输入轨迹状态实现.md>)。

科学 CLI 的 `decode` 必须显式提供 `--model-sources <JSON>`：清单位于模型目录外，以相对路径映射该完整、自包含的本地模型目录内全部文件的 SHA256，不缺项、不含目录外成员。输出也放在模型根外；解析后逃逸模型根的符号链接会被拒绝，不直接承诺兼容引用外部 blobs 的 Hub 快照。载模前、运行头及结束记录写出前分块读取核验实际文件；漂移时保留部分观测，不写完成末行。运行头另记实际模型 config、backend、device、dtype 和能力，调用者原 `sources` 标签保持原义。审计带模型来源的新记录时使用 `audit <raw> --sources <标签JSON> --model-sources <原模型清单JSON>`；缺少独立模型清单不能记来源完整。旧无模型来源字段的记录仍只比较原标签，不代表重新验证实际模型。`audit/compare` 不加载模型或重新生成观测。

旧逐条运行证据、日志、图和报告保留在固定历史/外部运行根，未恢复进 Git。历史读端测试从固定 Git 提交 `b8b20b5ada7fd860894114cbf224ce749af430cf` 按需提取原始 blob 到测试临时目录，核对对象哈希与写入字节；缺少 Git 对象直接失败，不下载或伪造原件。当前分析器和校验门读取这些不可变输入，不导入或执行归档源码，不修改原哈希与断言；相关15个参数项已恢复到 CPU 计划，不再排除。此验证只复核保存的历史观测与读端合同，不重新运行历史模型，也不代表全部历史结果已独立复验。

# 三、开发与验证

采用共享资源的工作树从`.shared/data`、`.shared/models`读取统一资源池；这两个池不按repo或研究topic隔离，只有`.shared/artifacts`按repo隔离。通用Study的ModelScope/HF及datasets缓存已接入这些消费者路径；Qwen3-8B已完成资源核验及本轮input/output对比。配置、兼容边界与验证见[共享资源接入记录](<docs/开发记录 Development Record/2026-11-21 跨仓库资源消费者接入.md>)。历史Run及旧专用脚本的资源绑定保留原义，不将新资源替换旧版本身份。
工作分支经 PR 面向 `dev`，完成检查并按当次明确授权集成，不自动发布。当前 HEAD 的本地结果、历史红项和未覆盖范围记在 PR 正文，不用旧提交结果代替。

执行离线 CPU 计划：`python tests/run.py --plan cpu-pr --output-root <源码树外的新验证目录>`。静态清单先验证必需项和精确排除，逐参数 setup/call/teardown 写独立记录，缺收集、缺终态、失败、跳过和证据写失败均非零。整批预算420秒，在测试边界检查；子进程测试各有有限超时，单个本地计算不支持强制中断。运行产物不进 Git。

本轮不调整现有 Actions、CI/CD 或设置。远端结果仅作参考，本地 CPU 回归不覆盖 CUDA、真实权重/数据、吞吐或采样分布保证。已有 CUDA 环境保持原样，不下载模型或覆盖 torch。

## 研发维护与文档现状

维护入口见 [仓库约定](REPO.md) 和 [研发文档导航](docs/README.md)。

Python 3.10+、PyTorch 与固定 Transformers 条件见 [pyproject.toml](pyproject.toml)，当前研究宿主为 `spec_mtp`。目录入口：[产品或库源码](src/spec_mtp/)、[研究声明与适配](studies/)、[测试](tests/)、[当前文档](docs/)。运行与测试按本 README、相关设计和实际配置选择，不把历史命令视为新的实验授权。

文档职责按 AGENTS.md 维护。通用调研不代替文献调研，研究计划不代替开发计划。历史测量在运行记录，结构调整在开发记录。飞书规范正文本次没有读到，入口索引不能代替那些正文。
