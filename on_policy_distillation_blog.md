# On-Policy Distillation

> **作者**: Kevin Lu, in collaboration with others at Thinking Machines
> **日期**: Oct 27, 2025
> **原文**: https://thinkingmachines.ai/blog/on-policy-distillation/
> **实现**: [Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)

---

## 目录

- [1. Introduction](#1-introduction)
- [2. Implementation](#2-implementation)
- [3. Distillation for reasoning](#3-distillation-for-reasoning)
- [4. Distillation for personalization](#4-distillation-for-personalization)
- [5. Discussion](#5-discussion)
- [6. Conclusion](#6-conclusion)

---

## 1. Introduction

LLM 的专家级表现来自多种能力叠加：输入感知、知识检索、计划选择、可靠执行。这需要一系列训练方法，可分为三个阶段：

- **Pre-training（预训练）**：教授语言运用、广泛推理、世界知识等通用能力。
- **Mid-training（中期训练）**：传授领域知识，如代码、医疗数据库、公司内部文件。
- **Post-training（后训练）**：塑造目标行为，如指令跟随、数学推理、聊天。

> 规模较小但训练强度更高的模型，在其训练的专业领域内，通常优于更大、更通用的模型。小模型的好处：本地部署（隐私/安全）、更易持续更新、节省推理成本。

### On-policy vs Off-policy

对"学生"模型进行后训练的方法分为两类：

- **On-policy training**：从学生模型自身采样 rollout，并赋予奖励。
- **Off-policy training**：依赖外部来源的目标输出，学生学习模仿。

| 方法 | 采样 | 反馈密度 |
|---|---|---|
| Supervised fine-tuning (SFT) | off-policy | dense（稠密） |
| Reinforcement learning (RL) | on-policy | sparse（稀疏） |
| **On-policy distillation (OPD)** | on-policy | dense（稠密） |

### 两种方法的缺陷

**RL 的缺点——反馈稀疏**：无论序列多长，每回合只教固定数量的比特。学生只知道最终答案错了，但不知道错误发生在哪一步（运算顺序错？还是算术错？）。

**Off-policy SFT 的缺点——错误累积（compounding error）**：学生在教师常去的情境学习，而非自己常去的情境。一旦学生犯了教师从未犯过的早期错误，就会偏离训练中见过的状态越来越远，尤其在长序列上问题更严重——学生必须学会**从自己的错误中恢复**。此外，学生可能学会模仿教师的风格和自信，却不具备其事实准确性。

> 国际象棋类比：
> - on-policy RL ≈ 独自下棋，输赢反馈每局一次，不知道哪步关键。
> - off-policy distillation ≈ 看大师下棋，但看到的都是新手很少遇到的局面。
> - **on-policy distillation ≈ 老师给你每一步棋打分（"失误"→"精彩"）**。

### 核心思想

从学生模型中采样轨迹，用高水平教师对每条轨迹的**每个 token** 打分。回到数学例子：对解题每一步打分，惩罚导致错误答案的步骤，强化正确执行的步骤。

本文应用 OPD 于：训练数学推理模型、训练结合领域知识与指令跟随的助手模型。OPD 应用于已具备预/中期训练能力基础的模型上。

**相关工作**：DAGGER（Ross et al., 2010）、process reward modeling（Lightman et al., 2023）、prior on-policy distillation work（Agarwal et al., 2023）、MiniLLM（Gu et al., 2023）、Qwen3 Team（2025）。使用 Tinker 训练 API 复现了 Qwen3 的结果：以 RL 的一小部分成本，在推理基准上达到相当性能。

---

## 2. Implementation

### 损失函数：reverse KL

选逐 token 的 reverse KL——在相同先验轨迹条件下，学生分布（π_θ）与教师分布（π_teacher）的散度：

```
KL(π_θ ‖ π_teacher) = E_{x~π_θ} [ log π_θ(x_{t+1} | x_{1..t}) − log π_teacher(x_{t+1} | x_{1..t}) ]
```

**奖励函数最小化 reverse KL**，推动学生在自己遇到的每个状态下逼近教师行为。学生与教师行为一致时 reverse KL 为零。**零折扣因子**：任何时间步只优化紧邻的下一个 token，不考虑未来 token（实践中 discount > 0 无增益）。

Reverse KL 的性质：

- **与 RL 天然协同**：RL 通常也优化序列级 reverse KL；但与大多数 reward model 不同，reverse KL **"不可 hack"**——低 KL 恒等于教师视角的高概率好行为。
- **mode-seeking**：学习单一特定行为（教师的行为），而非把分布摊平到多个次优选项。
- **减少 exposure bias**。

**计算上的优势**：

- 无需等 rollout 采样完成即可算奖励 → 可用更短/部分 rollout 训练。
- 查询教师 log-prob 只需大模型**一次前向传播**，轨迹由更小更便宜的学生生成。
- **不需要独立的 reward/labeling 模型**。（将蒸馏式逐 token 奖励与序列级环境奖励结合是未来研究方向。）

**实际例子**（SimpleBench）：学生 Qwen3-4B-Instruct-2507 把物理题当纯数学题做错；教师 Qwen3-235B-A22B-Instruct-2507 正确解答。教师惩罚的是"引导学生误入歧途的短语起始 token"——直觉上对应引导推理的关键"分叉 token"；最终答案虽错但不被惩罚，因为在前序序列条件下它完全可预测。

### 伪代码

实现基于 Tinker 的 RL 脚本（已实现采样、奖励计算、policy gradient 训练）。**实际只需一行改动**：在采用 KL 正则化的 RL 实现上，把正则化模型替换为教师。

```python
# Initialize teacher client (main):
teacher_client = service_client.create_sampling_client(
    base_model=teacher_config.base_model,
    model_path=teacher_config.load_checkpoint_path,
)

# Sample trajectories (main):
trajectories = do_group_rollout(student_client, env_group_builder)
sampled_logprobs = trajectories.loss_fn_inputs["logprobs"]

# Compute reward (compute_teacher_reverse_kl):
teacher_logprobs = teacher_client.compute_logprobs(trajectories)
reverse_kl = sampled_logprobs - teacher_logprobs
trajectories["advantages"] = -reverse_kl

# Train with RL (train_step):
training_client.forward_backward(trajectories, loss_fn="importance_sampling")
```

> 注：本文所有实验**未使用 logit (top-k) 蒸馏**，这可以用来进一步提高计算效率。

实验通常对已做过领域知识中期训练的模型应用 OPD。中期训练提高学生生成"落在教师分布内" token 的概率。**SFT（forward KL）负责扩展对 token 的支撑集，reverse KL 随后在初始化支撑集内做 mode-seeking。**

---

## 3. Distillation for reasoning

设置：用 Qwen3-32B 当教师，训练 Qwen3-8B-Base 的数学推理能力。

### 3.1 Off-policy distillation（SFT 初始化）

- 数据集：OpenThoughts-3（由 QwQ-32B 生成）。
- 在 400K prompts 上全参微调达到 **AIME'24 60%**。
- LoRA 在高容量数据集上落后于全参微调。
- 性能呈**对数线性增长**：初始提升便宜，后期昂贵。

把 SFT-400K 模型作为检查点，比较把 AIME'24 从 60% 提到 70% 的各种后训练方法。

- 继续 SFT（off-policy）：按 log-linear 外推约需 **2M prompts** 才能到 70%（假设 scaling law 不失效）。
- RL：Qwen3 报告用 17,920 GPU-hours 达到 67.6%（AIME'24），成本与 2M SFT 相近。
- **OPD**：从 400K SFT checkpoint 出发，约 **150 步**（~77K prompts × 4 samples）达到 **70%**。

### 3.2 实验结果对比

Qwen3 Technical Report, Table 21（AIME'24 / GPQA-Diamond）：

| 方法 | AIME'24 | GPQA-Diamond | GPU Hours |
|---|---|---|---|
| Off-policy distillation | 55.0% | 55.6% | 未报道 |
| + Reinforcement learning | 67.6% | 61.3% | 17,920 |
| **+ On-policy distillation** | **74.4%** | **63.3%** | **1,800** |

Qwen 团队报告 OPD 以 RL 十分之一的成本达到更高分数（74.4），正是本文工作的灵感来源。

### 3.3 计算成本对比

以 FLOPs 度量（这会高估 log-prob 计算的实际成本，因为它可被 GPU 并行化）：

| 方法 | AIME'24 | Teacher FLOPs | Student FLOPs | CE vs SFT-2M |
|---|---|---|---|---|
| Initialization: SFT-400K | 60% | 8.5×10^20 | 3.8×10^20 | – |
| SFT-2M (extrapolated) | ~70% | 3.4×10^21 | 1.5×10^21 | 1× |
| Reinforcement learning | 68% | – | – | ≈1× |
| **On-policy distillation** | **70%** | 8.4×10^19 | 8.2×10^19 | **9–30×** |

- 当 SFT 数据集给定或成本分摊到多次训练时，基准成本降低 **9×**（CE = (Student + Teacher) / (Student)）。
- 因教师 log-prob 计算可廉价并行，GPU 时成本降低更接近 **18×**。
- 若把教师的采样成本也计入 SFT 基线（无现成蒸馏数据集场景），总成本降低约 **30×**。

> 细节：实际上使用 Qwen3-8B 作为教师（性能略好于 32B），但计算对比仍以 32B 的 FLOPs 度量。LoRA（rank=32）SFT 后落后全参 13%，OPD 后仅落后 6%。

---

## 4. Distillation for personalization

### 场景

训练一个内部助手模型，同时满足两个要求：

1. **领域知识**（内部公司文档）——用 "internal QA" 评测。
2. **指令跟随行为**——用 IF-eval 评测。

起点是 Qwen3-8B（已后训练过指令跟随和 RL 推理）。先前研究表明 RL 只训练原始模型的一小部分子网络，进一步大量训练时行为很脆弱。

### 4.1 新知识训练会退化已有行为

- 常见缓解手段：在中期训练中混入"背景数据"（来自原始预训练分布）。本文用 Tulu3 prompts 用 Qwen3-8B 重新采样作为聊天背景数据。
- **on-policy 背景数据优于 off-policy**：从 Qwen3-8B 采样比从 Qwen3-32B 采样更能保持聊天能力，凸显数据源敏感性。
- 增加文档比例提升知识，但**没有任何权重能维持原始 IF-eval 表现**（即使 SFT 数据集 100% 聊天数据也不行）。
- 线性学习率下退化最终趋平并随 LR 衰减缓慢恢复，但永远无法完全恢复。
- **LoRA 不够**：学得更少，遗忘得一样多。

### 4.2 OPD 恢复后训练行为

用模型早期版本 Qwen3-8B 当教师，在 Tulu3 prompts 上做 OPD（此阶段与内部文档无关，仅用于恢复指令跟随）。使用早期版本当教师"重新调用"微调中丢失的能力，使 OPD 非常适合**持续学习**——可交替执行"新数据微调 + 蒸馏恢复行为"（类似 Cobbe et al. 的 Phasic Policy Gradient）。

实验结果：

| Model | Internal QA (知识) | IF-eval (聊天) |
|---|---|---|
| Qwen3-8B | 18% | 85% |
| + midtrain (100% 文档) | 43% | 45% |
| + midtrain (70% 文档) | 36% | 79% |
| **+ midtrain (70%) + distill** | **41%** | **83%** |

> 在 70-30 文档/聊天混合微调后，OPD 几乎完整恢复 IF-eval 且不丢失知识，并观察到聊天能力与内部 QA 知识之间的正迁移。

**本质**：把语言模型本身当作 reward model——高概率行为被奖励（类似 DPO 的洞察；与逆强化学习相关）。任何指令微调的开放权重模型都可用作这个意义上的 reward model，只需访问 `compute_logprobs` 函数。

---

## 5. Discussion

### 5.1 密集监督大幅提升计算效率

RL 和 OPD 都通过 reverse KL 学习（剪枝基础策略中的动作空间），区别在于**奖励密度**。信息论视角：RL 每回合只教 O(1) bits，蒸馏每回合教 O(N) bits（N = token 数）。

**自我蒸馏实验**（直接对比）：Qwen3-8B-Base（无 SFT）→ RL 训练（LoRA rank 128）得到教师 → 用 OPD 把该教师蒸馏回 base：

- OPD 学习 RL 训练策略的梯度步数少 **7–10×**，对应计算效率 **50–100×**。
- reverse KL 在不到 10 个梯度步内降到近零、恢复 AIME 分数，而 RL 需 70 步。
- 蒸馏在更短上下文也能学习（没有采样完成的奖励硬截断）；当 SFT 初始化较强（教师策略在学生支撑集内）时，可用更小 batch（每回合更多 bits 降低梯度噪声）。

### 5.2 蒸馏可有效复用训练数据（数据效率）

- RL 在同一 prompt 上多轮训练容易简单记忆最终答案；OPD 通过最小化 reverse KL 学习教师的**完整分布**而非记忆单个答案，可对同一 prompt 训练多个样本。
- **单 prompt 实验**：随机选 1 个 prompt（求极限题），20 步 × 256 rollouts = 5120 条评分序列，多轮训练后**大致达到教师水平**。
- 默认配置：64 prompts/batch、4 samples/prompt。

### 5.3 RL 在"语义策略空间"中搜索

- RL 的大部分计算花在**搜索**（rollout + credit assignment），而非梯度更新本身。
- 预训练在探索高维参数空间（信息量大、极难蒸馏）；RL 则是从已有权重中随机采样，"偶然"发现新策略。
- 一旦找到好策略，**蒸馏是学习它的捷径**：OPD 只需建模 RL 课程中的**最终策略**，无需建模中间策略（生产场景通常只关心最终策略）。
- 类比：科研发现后用自然语言传授很便宜；而运动技能（肌肉记忆）只能靠反复练习。

### 5.4 on-policy 学习作为持续学习的工具

- 先前工作发现 on-policy 学习（RL）比 off-policy 遗忘更少，但 RL 只能塑造行为、不能教新知识，不足以支撑持续学习。
- **反直觉实验**：在 KL=0 的自身采样数据（Tulu3 prompts 由 Qwen3-32B 在 temperature=1.0 采样）上做 SFT，任何大于零的实用学习率都会导致 IF-eval 退化。
  - 解释：KL 期望为 0，但每个有限 batch 的实际分布有微小偏差 → 非零梯度更新使模型偏离原策略 → 随时间变成 off-policy，重新引入长序列误差累积。
- **OPD 始终保持 on-policy，且教师固定，学生收敛于教师的期望行为，不会像 SFT 那样在自蒸馏场景退化**——这使 OPD 成为持续学习的有力工具。

---

## 6. Conclusion

- OPD 结合了两种范式的优势：**on-policy 训练的可靠性能 + dense reward 信号的成本效益**。
- 通过学生 on-policy 采样 + 教师 dense 监督，OPD 以远低于高计算 RL 的成本达到前沿能力。
- 实现见 Tinker cookbook。未来方向：蒸馏的新应用、改进教师监督的方法、提高数据效率与持续学习。

> Thinking Machines 的使命：赋予人们兼具前沿性能、适应性与个性化的 AI 模型。On-policy distillation 是实现这一目标的强有力工具。

---

## Citation

```bibtex
Lu, Kevin, et al. "On-Policy Distillation." Thinking Machines Lab Blog, Oct 2025.
https://thinkingmachines.ai/blog/on-policy-distillation/
```
