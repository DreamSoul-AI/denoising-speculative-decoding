# 研发文档导航

去噪推测解码的研究与工程维护。研究路线和执行条件以唯一研究计划、开发计划及下文现有边界为准。

| 任务 | 入口 |
| --- | --- |
| Input 历史总体讨论 | [Input探测状态与四组方案](<研究记录 Research Record/2026-11-27 Input探测状态与四组方案.md>) |
| 探索性研究方法 | [两条研究路线与待定接口](<研究方法 Research Method 去噪推测解码.md>) |
| 启森静态 K 的数学与推理时序 | [仿射校正与输入平滑](<研究方法 Research Method 去噪推测解码.md#与启森的仿射校准对齐时序>) · [岭回归与 Kalman 的关系](<计划 Plans/研究计划 Research Plan/静态 K 的拟合与泛化.md#r100-冻结-k-的-kalman-可解释性>) |
| 当前研究问题、下一项与专题入口 | [研究计划目录](<计划 Plans/研究计划 Research Plan/README.md>) |
| ESP算法 | [ESP](<算法说明 Algorithm Description/算法说明 Algorithm Description ESP.md>) |
| 平滑与滤波算法 | [EMA／Holt](<算法说明 Algorithm Description/算法说明 Algorithm Description EMA与Holt.md>) · [Kalman](<算法说明 Algorithm Description/算法说明 Algorithm Description Kalman.md>) |
| 项目说明与使用 | [README.md](../README.md) |
| 仓库专用工作约定 | [REPO.md](../REPO.md) |
| 开发记录 | [INDEX.md](<开发记录 Development Record/INDEX.md>) |
| 研究阶段结论 | [Input M-only 四臂开发结论](<研究记录 Research Record/2026-11-29 Input M-only 四臂开发结论.md>) |
| 8B表示路线比较 | [8B输入输出路线比较](<研究记录 Research Record/2026-11-21 8B输入输出路线比较.md>) |
| 4B／8B方案总表 | [统一对照与缺格](<研究记录 Research Record/2026-11-21 4B与8B统一对照.md>) |
| 运行记录 | [INDEX.md](<运行记录 Run Record/INDEX.md>) |
| 通用调研 | [通用调研](<通用调研 General Search/去噪推测解码 通用调研 General Research.md>) |
| 文献调研 | [文献调研](<文献调研 Literature Search/去噪推测解码 文献调研 Literature Review.md>) |
| 代码架构设计 | [架构设计](<代码架构设计 Code Architecture Design/架构设计 Architecture Design 去噪推测解码.md>) |
| 代码结构设计 | [代码结构设计](<代码结构设计 Code Structure Design/代码结构设计 Code Structure Design 去噪推测解码.md>) |
| 开发计划 | [开发计划](<开发计划 Development Plan/开发计划 Development Plan 去噪推测解码.md>) |
| 活动缺陷 | [缺陷记录](<缺陷记录 Bug Report 去噪推测解码.md>) |

现行设计与计划从对应入口维护。历史开发、运行证据和研究素材按原有记录定位，保留实际日期、版本及证据来源。

## 开发与验证入口

- [科学 CLI](../src/spec_mtp/__main__.py)
- [包与命令配置](../pyproject.toml)
- [测试清单](../tests/manifest.json)
- [CPU 检查工作流](../.github/workflows/cpu-checks.yml)
