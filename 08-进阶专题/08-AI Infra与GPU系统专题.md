# AI Infra 与 GPU 系统专题

> 本章导读：AI Infra 面试常被误解为“背 GPU 型号和并行缩写”。真正拉开差距的是：能否从 FLOPs、带宽、显存和通信量出发，解释一个 kernel、一次训练任务或一个推理服务为什么慢、慢在哪、怎么改。2026 年的面试还加入了 FP4/FP8、MoE All-to-All、prefix cache、PD 分离、长上下文 KV 分层和 Agent 运行时等系统问题。
>
> 阅读建议：第 1–2 节建立硬件与 roofline 直觉；第 3–4 节看 kernel 与精度；第 5 节看分布式通信；第 6–8 节把推理服务、平台与故障排查串起来。配套：`08-进阶专题/02-分布式训练与显存计算.md`、`08-进阶专题/03-推理系统与容量规划.md`。

## 核心要点

- 性能分析先问“计算受限还是访存受限”，用算术强度与 roofline 判断，不要一上来就换卡或加机器。
- GPU 的 HBM 容量/带宽和 SM 上的 SRAM/寄存器是不同层级的资源；FlashAttention 的收益核心是减少 HBM 读写，而不是降低渐近 FLOPs。
- 一个 kernel 的性能取决于并行度、访存合并、共享内存/寄存器、占用率、流水与启动开销；融合不是免费的。
- BF16 保留 FP32 的指数范围但减少尾数；FP8/FP4 必须配合缩放策略、校准和稳定性处理，低比特不等于零成本。
- 分布式训练不是“卡越多越快”：TP/FSDP/PP 的通信模式、拓扑和重叠方式不同，通信量估算和 straggler 排查是基本功。
- Prefill 通常计算密集，decode 通常受权重/KV 带宽限制；量化、批处理、连续批处理、PagedAttention、chunked prefill、prefix cache 和投机解码各自优化不同瓶颈。
- 服务指标要看 TTFT、TPOT/ITL、P95/P99 和 goodput（满足 SLO 的有效吞吐），平均吞吐会掩盖 SLO 违约。
- 训练/推理平台的稳定性问题往往是系统问题：慢节点、NCCL 超时、OOM、碎片、抢占、数据加载与检查点都会拖垮有效算力。
- Agent 应用把“一次模型调用”变成多轮工具调用与沙箱执行，容量规划要同时算模型、CPU/内存、沙箱和外部工具延迟。
- 诊断要有可证伪的假设：先分层定位，再采集指标/日志/trace，最后做单变量对照实验。

## 1. 六层技术地图

| 层级 | 关注点 | 常见面试题 |
| --- | --- | --- |
| 硬件 | GPU SM、HBM、SRAM、NVLink/IB、CPU/SSD | 显存带宽、算力、互联拓扑 |
| Kernel/算子 | CUDA/Triton、访存、融合、量化 GEMM、Attention | 为什么 FlashAttention 快、怎么优化 GEMM |
| 编译/运行时 | CUDA Graph、torch.compile/Inductor、XLA、TVM | 图优化、动态 shape、启动开销 |
| 分布式/训练 | DP、TP、FSDP/ZeRO、PP、EP、CP、checkpoint | 70B 怎么切、AllReduce 通信量 |
| 推理服务 | vLLM/SGLang/TensorRT-LLM、调度、KV 管理 | prefill/decode、PagedAttention、PD 分离 |
| 平台与应用 | 多租户配额、故障恢复、观测、Agent runtime | 利用率、SLO、成本、长尾与容量 |

回答框架：**约束（模型/精度/延迟/预算）→ 资源账（FLOPs/字节/显存/通信/存储）→ 瓶颈判断 → 方案与实验**。数字一定要带假设。

## 2. GPU 硬件与 Roofline

### 2.1 计算单元与存储层级

- **SM（Streaming Multiprocessor）**：包含 warp 调度器、CUDA Core、Tensor Core、寄存器文件和共享内存；warp 通常 32 线程。
- **SRAM（共享内存/L1、寄存器）**：容量小（每个 SM 约百 KB 量级，随架构变化）但延迟低、带宽高；融合 kernel 的关键是把数据留在片上复用。
- **HBM（高带宽显存）**：容量大（数十到上百 GB）、带宽高（数 TB/s，具体看型号），但相对片上仍慢；容量和带宽是不同瓶颈。
- **L2 cache**：跨 SM 共享，可帮助复用；通信库也使用 L2 与 NVLink。
- **NVLink/InfiniBand**：机内 GPU 高速互联（数百 GB/s 到 TB/s 量级，具体代际不同）；跨机用 IB/RoCE。TP 常限制在节点内 NVLink 域，跨节点优先 PP/DP/EP 等通信模式。

| GPU（公开规格，约数） | 显存 | HBM 带宽 | BF16 稠密 Tensor 算力（不含稀疏） | 备注 |
| --- | --- | --- | --- | --- |
| A100 SXM 80GB | 80GB | 约 2.0 TB/s | 约 312 TFLOPS | 成熟训练/推理，NVLink 600GB/s |
| H100 SXM 80GB | 80GB | 约 3.35 TB/s | 约 990 TFLOPS | FP8 约 2 倍，NVLink 900GB/s |
| H200 SXM 141GB | 141GB | 约 4.8 TB/s | 与 H100 同代相近 | 主要提升显存容量和带宽 |

> 规格是数量级与公开口径，实际可用值会受功耗、频率、集群和软件栈影响；面试时说出“以官方规格为准”比背具体小数更安全。

### 2.2 Roofline 与算术强度

对一次计算，定义算术强度

$$
I=\frac{\text{FLOPs}}{\text{Bytes moved}}\quad(\text{FLOP/byte})
$$

若硬件峰值算力为 $P_{\text{peak}}$、可达带宽为 $\text{BW}$，roofline 上界近似：

$$
T\ge\max\left(\frac{\text{FLOPs}}{P_{\text{peak}}},\ \frac{\text{Bytes}}{\text{BW}}\right)
$$

拐点约为 $P_{\text{peak}}/\text{BW}$（H100 BF16 约 $990/3.35\approx 295$ FLOP/byte，量级估算）。算术强度低于拐点通常访存受限，高于拐点才可能吃满 Tensor Core。

**例：70B 模型 BF16 解码为什么慢？** 权重约 $140$GB，batch=1 每生成 1 个 token 需读一遍权重，时间下限约 $140\text{GB}/3.35\text{TB/s}\approx 42$ms（理想估算），对应约 24 token/s 上限；实际还受 KV、调度、kernel 效率影响。增大 batch 会分摊权重读取并提高算术强度，但先受 KV Cache 显存限制。Prefill 阶段一次处理很多 token，GEMM 维度大，更容易计算受限。

## 3. Kernel、CUDA 与 Triton

### 3.1 基本概念

- **线程组织**：thread → warp（32）→ block（C TA）→ grid；block 调度到 SM 上执行。
- **访存合并（coalescing）**：相邻线程访问连续内存，才能合并为更少的内存事务；stride 访问会浪费带宽。
- **共享内存与 tile**：把一块矩阵搬入 SRAM 复用，是 GEMM、LayerNorm、Attention 优化基础；要避免 bank conflict。
- **占用率（occupancy）**：由每 block 线程数、寄存器、共享内存决定；占用率高不一定快，关键是隐藏延迟与避免 register spill。
- **融合（kernel fusion）**：减少中间张量写回 HBM 和 kernel 启动；例如 fused LayerNorm、SwiGLU、Softmax+CrossEntropy。坏处是寄存器压力、代码复杂、复用性下降。

### 3.2 FlashAttention 与在线 Softmax

标准 Attention 需要把 $S\times S$ 的注意力矩阵写入 HBM。FlashAttention 分块计算，用在线 softmax 更新局部最大值与归一化因子，避免保存完整矩阵：

$$
m_i=\max(m_{i-1},\tilde m_i),\qquad
l_i=l_{i-1}e^{m_{i-1}-m_i}+\tilde l_i e^{\tilde m_i-m_i}
$$

最终用 $l$ 归一化各块的输出并累加。它不改变精确结果（不是近似注意力），但减少 HBM 访问，使 Attention 在速度/显存上显著改善；复杂度仍是 $O(S^2d)$（线性/稀疏注意力才改变渐近项）。

### 3.3 Triton 与编译器

- Triton 以 block 级程序写 GPU kernel，开发者指定 `BLOCK_SIZE`、tile 和内存布局，编译器负责线程映射；写 GEMM/Attention/softmax 比裸 CUDA 快迭代，但性能仍受 tile、掩码、寄存器、共享内存和访存合并影响。
- `torch.compile`/Inductor 做图捕获、算子融合、布局与代码生成；CUDA Graph 降低小 kernel 的启动开销，适合固定 shape 的 decode/小 batch，但动态 shape 和权重/缓存变化要处理。
- 优化顺序：先用 profiler/trace 确认瓶颈（带宽、算力、同步、启动、通信），再做融合、布局/分块、并行度或算法改变；不要先写自定义 kernel。

## 4. 精度与数值格式

| 格式 | 指数位 | 尾数位 | 特点 | 常见用途 |
| --- | --- | --- | --- | --- |
| FP32 | 8 | 23 | 范围大、精度高 | 主权重、累加、优化器状态 |
| TF32 | 8 | 10 | Tensor Core 加速，精度低于 FP32 | 矩阵乘输入（需框架开关） |
| FP16 | 5 | 10 | 快但范围窄，易溢出/下溢 | 混合精度前向/反向 |
| BF16 | 8 | 7 | 范围接近 FP32，尾数少 | LLM 训练/推理主流 |
| FP8（E4M3/E5M2） | 4/5 | 3/2 | 需缩放、校准；对异常值敏感 | 推理/部分训练 |
| FP4（如 E2M1） | 2 | 1 | 需块缩放与 QAT/校准 | 极低比特推理/探索性训练 |

- 混合精度常用 FP32 master weights、BF16/FP16 前向与梯度、FP32 归约/softmax；loss scaling 主要针对 FP16 的动态范围问题。
- FP8/FP4 的核心是缩放（per-tensor/per-channel/per-block）和校准；激活异常值、注意力 logits、梯度和归约精度都可能破坏稳定性。
- 量化收益要同时看：显存、带宽、算力、kernel 是否支持、精度损失、校准/编译成本。不是位宽减半，速度就翻倍。

## 5. 分布式通信与并行

### 5.1 集合通信

| 操作 | 输入 → 输出 | 常见场景 |
| --- | --- | --- |
| Broadcast | 1 份 → 所有 rank | 参数/元数据分发 |
| AllReduce | 所有 rank 求和并拿到完整结果 | DP 梯度同步 |
| AllGather | 各 rank 分片 → 所有 rank 完整 | FSDP/ZeRO 参数收集、序列并行 |
| ReduceScatter | 各 rank 贡献 → 各 rank 拿到归约分片 | FSDP/ZeRO 梯度、Ring AllReduce 内部 |
| All-to-All | 每个 rank 向其他 rank 发送不同分片 | MoE token 路由、EP 专家并行 |

Ring AllReduce（大消息带宽项）约传输 $2\frac{N-1}{N}S$ 字节，其中 $S$ 是总数据量；还包含与跳数相关的延迟项。AllReduce = ReduceScatter + AllGather；FSDP 用 AllGather 收集参数、ReduceScatter 归约梯度，通信可以分块与计算重叠。

### 5.2 并行方式

| 方式 | 切什么 | 通信 | 适合 | 主要代价 |
| --- | --- | --- | --- | --- |
| DP | 数据 batch | 梯度 AllReduce | 扩展吞吐 | 显存不降（每卡仍存完整模型/优化器） |
| FSDP/ZeRO | 参数、梯度、优化器状态分片 | AllGather/ReduceScatter | 单卡放不下模型 | 通信频率高，需重叠与分片 |
| TP | 层内矩阵乘 | 每层 AllReduce/AllGather | 节点内 NVLink、低延迟 | 通信频繁，跨节点代价高 |
| PP | 按层切分 | 阶段间激活传输 | 跨节点、超大模型 | 流水线气泡、调度复杂 |
| EP | MoE 专家 | All-to-All | 大 MoE | 负载不均、网络热点 |
| CP/SP | 序列/上下文 | 注意力相关通信 | 长序列训练/推理 | 通信与实现复杂 |

**典型配置思路**：先让模型/优化器状态能放进显存（ZeRO/FSDP/TP），再优化吞吐（DP/PP/EP/CP），把高频通信（TP）尽量放在 NVLink 域，用 profiler 看通信与计算是否重叠、是否存在 straggler。70B 的具体算例见 `08-进阶专题/02-分布式训练与显存计算.md`。

故障排查：NCCL 超时先看慢节点（GPU 降频、ECC、PCIe、网络抖动、数据加载不均），不要只调大 timeout；All-to-All 热点要看专家路由均衡和网络拥塞；通信与计算未重叠要看 bucket/分块和流同步。

## 6. 推理服务系统

### 6.1 两阶段瓶颈

- **Prefill**：一次并行处理输入 token，GEMM 大、通常计算受限；长 prompt 的 prefill 会卡住同卡上的 decode。
- **Decode**：逐 token 自回归，小矩阵乘/向量乘，通常受权重与 KV Cache 带宽限制；batch 增大可提高算术强度。

优化手段对应的瓶颈：

| 手段 | 主要解决 | 代价/边界 |
| --- | --- | --- |
| 连续批处理（continuous batching） | 动态拼批、提高 GPU 利用率 | 请求调度与延迟干扰，需公平性 |
| PagedAttention / KV 分页 | 减少 KV 碎片、按需分配、支持共享 | 页表开销、访问模式更复杂 |
| Chunked prefill | 长 prefill 切块与 decode 混批 | 增加调度复杂度，影响 TTFT |
| Prefix caching | 复用相同前缀 KV | 命中率依赖负载，需版本/租户隔离 |
| PD 分离 | prefill/decode 独立扩缩容与隔离 | KV 传输、资源利用率下降 |
| 投机解码 | 用草稿模型一次验证多 token，降低 decode 步数 | 接受率/草稿成本决定收益，需校验正确性 |
| 量化 | 降显存与带宽需求 | 精度、kernel 支持、校准成本 |

### 6.2 指标与容量

- **TTFT（Time to First Token）**：首 token 延迟，包含排队、prefill、网络；长输入/长上下文时容易恶化。
- **TPOT（Time Per Output Token）或 ITL（Inter-token Latency）**：decode 每输出 token 的时间；交互体验看 P95/P99。
- **Goodput**：单位时间满足 SLO 的请求数，不能只看总 TPS。容量规划要算峰值请求、输入/输出 token、KV、批大小与冗余，例：

$$
N_{\text{GPU}}\approx
\left\lceil\frac{\text{QPS}_{\text{peak}}\cdot(T_{\text{out}}+T_{\text{in}}\cdot r_{\text{prefill}})}
{R_{\text{eff}}\cdot U}\right\rceil
$$

其中 $r_{\text{prefill}}$ 把输入 token 折合成等效输出开销，$R_{\text{eff}}$ 为单卡有效输出吞吐，$U$ 为预留安全系数（量级估算）。真实数字必须压测，不能照搬公式。

### 6.3 一个算例（量级估算）

假设在线对话峰值 100 QPS，平均输入 2,000 token、输出 300 token；单卡有效输出约 2,000 token/s（含调度与安全余量），prefill 等效按 1:8 折算（仅示例）。则每请求等效输出约 $300+2000/8=550$ token，峰值等效输出 $5.5\times10^4$ token/s，粗略需要约 28 张卡，再按 N+1 冗余与峰值系数留余量到 36–40 张卡。若输入更长或 SLO 要求 P99 TPOT 更低，所需卡数会明显增加；KV 容量和 prefill 峰值也要单独核算。

## 7. 平台、容错与 Agent 运行时

- **调度**：训练需要 gang scheduling（一组卡同时启动）、配额、优先级和抢占；推理需要按模型/租户隔离、弹性扩缩容、预热与优雅退出。
- **容错**：checkpoint 频率由故障间隔与恢复成本权衡；保存/加载要异步、校验完整、支持分片和版本；推理要健康检查、熔断、重试预算和降级。
- **慢节点与长尾**：单个慢 GPU/节点会拖慢同步训练；用 step time 分布、NCCL 日志和逐卡指标定位；推理长尾来自排队、长输出、工具等待、缓存未命中和内存拷贝。
- **多租户**：显存/算力配额、优先级、请求隔离、数据与 KV 隔离、安全沙箱；Agent 平台还要管理沙箱生命周期、工具网关、凭证和审计。
- **Agent 运行时容量**：除了模型 QPS，还要估算并发沙箱数、工具调用次数、CPU/内存与外部依赖；长任务按步数/时长预算和持久化状态计费。

## 8. 故障排查手册

| 现象 | 优先怀疑 | 检查顺序 | 常见修复 |
| --- | --- | --- | --- |
| GPU 利用率高但 goodput 低 | kernel 低效、调度不公平、无效重算 | profile、SLO 分布、kernel timeline | 融合/批处理/隔离长请求/PD 分离 |
| Decode TPOT 突然变高 | KV 碎片、长 prefill 抢占、带宽拥塞 | batch/序列长度分布、KV 使用、GPU 频率 | 分页/配额、chunked prefill、PD 分离 |
| 训练 step time 抖动 | 慢节点、通信、数据加载、checkpoint | 逐卡 step、NCCL、DataLoader、存储 | 隔离坏节点、异步 checkpoint、预取 |
| Loss spike / NaN | 数值、学习率、数据、并行归约 | grad norm、loss scale、异常样本 | 梯度裁剪、降学习率、回滚 checkpoint |
| NCCL 超时 | 某卡/网络慢、资源抢占、死锁 | 节点日志、拓扑、GPU 错误 | 换节点、限 TP 域、优化重叠/超时 |
| 长上下文显存 OOM | KV 线性增长、碎片、临时激活 | 排序长度、分块、KV 量化 | 准入控制、压缩/稀疏、分层 KV |

## 9. 高频问答

### Q1：如何判断一个算子是计算受限还是访存受限？
算 FLOPs 和必要的数据读写字节，求算术强度，和机器拐点 $P_{\text{peak}}/\text{BW}$ 比较；再用 profiler 验证。Decode batch=1 通常访存受限，大矩阵 GEMM 往往计算受限。

### Q2：FlashAttention 为什么快？它改变了复杂度吗？
通过分块和在线 softmax 避免把 $S\times S$ 注意力矩阵写回 HBM，减少访存和显存，仍是精确注意力；时间复杂度仍为 $O(S^2d)$。

### Q3：BF16 和 FP16 的区别？
BF16 指数位 8、尾数 7，范围接近 FP32，训练更抗溢出；FP16 尾数 10、指数 5，精度更高但范围窄，需要 loss scaling。BF16 也常用于推理。

### Q4：FP8/FP4 量化的关键难点？
缩放策略、异常值处理、校准数据、kernel/硬件支持，以及精度和系统收益的权衡；低比特还要关注注意力、归约和非线性层是否保持足够精度。

### Q5：Ring AllReduce 通信量是多少？FSDP 为什么用 AllGather/ReduceScatter？
大消息下约 $2\frac{N-1}{N}S$ 字节；FSDP 把参数/梯度/优化器状态分片，用 AllGather 临时收集参数、ReduceScatter 归约梯度，降低每卡显存并可与计算重叠。

### Q6：TP、PP、DP、EP 怎么选？
TP 通信频繁，尽量放节点内 NVLink；PP 适合跨节点切层但处理流水线气泡；DP 扩展吞吐；EP 用于 MoE 但 All-to-All 和负载均衡难。先满足显存，再优化通信和吞吐。

### Q7：Prefill 和 Decode 为什么分开调度？
Prefill 并行处理输入、计算密集、长请求会阻塞同卡 decode；Decode 逐 token、受带宽和 KV 限制。Chunked prefill/PD 分离可以隔离或混合优化，但带来调度、KV 传输和资源利用率的代价。

### Q8：PagedAttention 解决了什么？
把 KV Cache 按块分页管理，减少连续分配导致的内部/外部碎片，支持按需增长和前缀共享；类似操作系统虚拟内存，代价是页表和多级寻址。

### Q9：投机解码的加速比由什么决定？
草稿模型的生成成本、接受率、验证/采样开销和目标模型 batch 效率。接受率低时草稿成本可能抵消收益；要保证采样分布正确性（如 speculative sampling 的接受-拒绝修正）。

### Q10：训练时 GPU 利用率低怎么查？
先看时间花在哪：数据加载、通信等待、checkpoint、CPU 预处理、kernel launch 或真实计算不足；用逐卡/逐阶段 profile 和 NCCL 日志定位，再做预取、重叠、批大小/并行策略调整。

### Q11：Agent 平台容量规划和普通推理有什么不同？
除了模型 token，还要估沙箱并发、CPU/内存、工具调用次数和长尾等待；任务按需持久化状态、审批和重试。只按模型 QPS 算会低估平台瓶颈。

### Q12：多租户 GPU 平台如何防噪声邻居？
配额与优先级、MIG/资源分区或独立池、请求限流与抢占、KV/缓存隔离、队列公平性、SLO 监控与熔断；高风险/大客户用专属资源池。

> 本文档为面试复习资料，硬件规格与性能数字会随产品和软件版本变化，请以官方规格、实际压测和 profiler 为准。

## 来源与延伸

以下 star 数为 shields.io 公开接口在 2026-12-22 左右的约数，只说明资料体量：

- [liguodongiot/llm-action](https://github.com/liguodongiot/llm-action)（约 25k★）：覆盖 LLM 训练、推理、压缩、AI 编译器、AI Infra、分布式训练、推理引擎和部署，适合按目录查具体工具与论文。
- [adongwanai/AgentGuide](https://github.com/adongwanai/AgentGuide)（约 13k★）：`23-frontier-interview-guides/ai-infra.md` 给出了六层技术地图和性能诊断框架，适合作为本章面试提纲的对照。
- [datawhalechina/how-agentic](https://github.com/datawhalechina/how-agentic)（约 2.2k★，2026-12 发布）：包含 Agent Infra、KV/prefix cache 与 Agent 运行时相关内容，反映 2026 年末的系统关注点。
- [wdndev/llm_interview_note](https://github.com/wdndev/llm_interview_note)（约 15k★）：分布式训练、推理、量化等主题的系统化笔记，可用于查漏。
- 公开规格与文档：NVIDIA A100/H100/H200 数据表、CUDA C++ Programming Guide、Triton 文档、NCCL 文档、FlashAttention（arXiv:2205.14135）与 PagedAttention/vLLM 论文；具体数字以官方最新版本为准。
