# RISC：异步强化学习状态一致性与可恢复执行研究规格

状态：研究设计；尚未声称任何新实验已运行（2026-12-18）。
研究背景：此前 RLlib 贡献中已暴露 EnvRunner / Learner 权重版本、module-only state mutation、stale state rejection 与 checkpoint round-trip 等真实边界问题。历史 PR 关闭不等于上游采用；本规格从这些问题抽象出更完整、可检验的状态一致性模型。

## 1. 研究问题

异步 RL 系统中的策略参数、归一化统计、优化器状态、模块拓扑、采样器状态和 checkpoint 可能来自不同训练时刻。单独维护一个 weights sequence number 不足以证明整个训练状态是一致快照。

RISC（Reinforcement-learning Integrity and State Consistency）研究：如何在异步采样、模块增删、部分恢复和分布式 checkpoint 下，定义可验证的状态版本关系，拒绝不兼容的状态组合，并尽量降低同步开销。

## 2. 状态模型

将 learner / runner 状态表示为 manifest M：
- policy parameters：module_id -> tensor state hash；
- policy epoch：单调递增的训练版本；
- module topology：模块集合、mapping 版本和 spec hash；
- optimizer state：optimizer type、step、parameter-group hash；
- normalization state：running mean / variance、count、schema version；
- sampler state：EnvRunner id、episode / fragment cursor、policy epoch；
- RNG state：可复现随机流标识；
- checkpoint lineage：parent checkpoint id、完整性 hash。

状态 manifest 的版本是向量而不是单一标量。不同字段允许有不同更新频率，但必须声明兼容关系。

## 3. 核心不变量

I1 Monotonicity：同一 module lineage 的已发布 policy epoch 不得因 stale payload 回退。
I2 Atomic publication：module state 与对应 mapping / manifest 必须作为一个逻辑事务发布；不能先让采样器使用新 mapping，再补装权重。
I3 Provenance：module-only force install 必须留下新 provenance token；不能在版本号不变时伪装成完全相同状态。
I4 Optimizer coherence：优化器状态只能绑定到参数 schema 与 lineage 兼容的 module state。
I5 Normalizer coherence：观测归一化统计必须与其声明的数据分布窗口 / 版本绑定。
I6 Checkpoint closure：恢复一个 checkpoint 时，所有必需组件要么一致恢复，要么显式降级为不完整恢复；禁止静默混合不同时刻的组件。
I7 Idempotence：重复接收同一个 manifest 不应重复改变有效状态。
I8 Partial-order safety：若两个状态之间不存在可证明的祖先关系或兼容关系，系统应拒绝自动覆盖并报告 conflict。

## 4. 算法设计：Versioned State Manifest (VSM)

### 4.1 版本向量

定义 V = (e_policy, e_topology, e_optimizer, e_normalizer, e_sampler, e_rng, lineage)。每个组件有 content hash 与 parent reference。

不能简单比较向量大小来决定可合并性。只有在 schema、lineage 和依赖边兼容时，才允许逐组件合并。

### 4.2 更新事务

1. 生成候选 state manifest；
2. 校验所有组件 hash、schema、parent lineage；
3. 对 stale / forked lineage 做拒绝或显式 conflict；
4. 在隔离区装载 candidate modules；
5. 验证 optimizer / normalizer / topology 兼容；
6. 原子发布新 manifest 指针；
7. 让 EnvRunner 根据 manifest digest 拉取所需组件；
8. 记录 ack / lag / skipped update 统计。

失败时回滚到旧 manifest，不允许只发布 mapping 或只发布参数。

### 4.3 同步策略

比较 full-state sync、module-only sync、delta sync、pull-if-newer 和 bounded-staleness sync。同步策略不能绕过 provenance 校验；节省带宽不应导致隐式混合状态。

## 5. 可证伪假设

H1：VSM 能检测单一 weights_seq_no 无法检测的跨组件错配（例如参数更新但 optimizer / normalizer 未更新）。
H2：原子 manifest 发布减少因 mapping / weights 更新顺序导致的随机初始化或旧策略执行。
H3：在给定最大 staleness 下，组件级 delta sync 可减少传输字节，同时不增加状态不一致率。
H4：部分 checkpoint 恢复若显式标记缺失组件，比静默默认初始化更容易检测和恢复训练质量回归。
H5：版本向量与 lineage 校验不会造成不可接受的 learner / runner 同步开销。

## 6. 故障注入基准

构造确定性 CPU 测试场景：
- stale policy payload；
- equal epoch / different content hash；
- module-only mutation without epoch advance；
- module topology change during rollout；
- optimizer state from prior parameter schema；
- normalization stats from another dataset window；
- partial checkpoint with missing optimizer / RNG / sampler state；
- duplicate delivery and out-of-order delivery；
- runner restart during publication；
- concurrent module add/remove and mapping update。

每个场景记录预期 accept / reject / conflict，不能只检查不抛异常。

## 7. 强基线

B0：现有 scalar weights sequence gate；
B1：全量同步 / checkpoint；
B2：module-only sync；
B3：组件 hash 校验但无 lineage；
B4：VSM 完整方案；
B5：VSM 去掉 atomic publication；
B6：VSM 去掉 optimizer / normalizer coherence。

指标：silent inconsistency rate、stale rollback rate、false rejection、recovery success、time-to-recover、sync bytes、sync latency、learner throughput、sample efficiency。

## 8. 实施阶段

Phase A：纯 Python 状态 manifest schema 与确定性单元测试；
Phase B：基于真实 RLModule / Learner state 的 native CPU 测试；
Phase C：模拟多 EnvRunner 的乱序、重复和并发状态更新；
Phase D：checkpoint 部分恢复与 optimizer / normalizer 一致性；
Phase E：在 Ray/RLlib 原生 actor runtime 中验证；
Phase F：与现有 sync_weights / checkpoint API 对接，拆成最小可审查 upstream patch。

## 9. 评价与上游策略

历史 #67103 / #67131 / #67329 因不可见的 Buildkite Microcheck 阻塞且缺少维护者可操作反馈，后来关闭；不应重开整批旧 PR。新工作必须先在 fork 侧构造 exact-head native red/green，再选择一个窄而独立的上游问题提交。

先研究、验证、审计，再决定是否向 Ray 上游提交；不把本研究文档当作已实现算法或正式采用。

## 10. 第一阶段交付

1. VSM JSON schema 与规范化 hash；
2. 单调版本、lineage、幂等与 conflict resolver 的纯 CPU reference implementation；
3. 10 类故障注入测试；
4. 与 scalar sequence gate 的对照表；
5. 组件一致性和同步开销报告；
6. 独立审计报告，特别检查 partial restore 是否误将默认状态视为有效状态。