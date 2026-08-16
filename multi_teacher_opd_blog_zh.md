# 多教师在线蒸馏（Multi-Teacher On-Policy Distillation）

> 原文抓取自 https://yumoxu.notion.site/multi-teacher-on-policy-distillation
> 作者：Yumo Xu | 日期：2026 年 4 月 29 日（2026 年 7 月 29 日更新）
> **更新说明：** 2026 年 7 月 29 日更新：我们很高兴看到 [Kimi K3](https://arxiv.org/pdf/2607.24653) 也采用了多教师在线蒸馏。本文已更新其"九个教师、领域 × 推理强度"设置的细节。


### 引言：为什么需要 OPD？

现代后训练存在一个"跷跷板问题"：数学 RLVR 会缩短推理痕迹、损害开放式写作；RLHF 换来偏好对齐却以牺牲严格的指令跟随为代价；工具调用 RL 又会偏离 STEM 基准。当每个专项化阶段都在与其它阶段相互牵制时，要交付一个能同时保住所有能力的模型就变得很困难。

在线蒸馏（On-policy distillation, OPD）已成为一种标准的解法。其思想是：从**学生**采样轨迹，然后沿这些 rollout 用反向 KL 让学生的分布去匹配**教师**的分布。你得到的是一种稠密的、逐 token 的监督信号，几乎无需改动就能嵌入 GRPO 式的训练循环。其自然的延伸是多教师在线蒸馏（MOPD）：把每个能力最强的 checkpoint 都作为教师，让学生一次性吸收它们。教师通常与学生共享 tokenizer 和血统，因此工程开销很小。

本文解读 2026 年的五份前沿技术报告，它们都收敛于 MOPD，但用法各不相同：[MiMo-V2-Flash（1 月）](https://arxiv.org/pdf/2601.02780)、[GLM-5（2 月）](https://arxiv.org/pdf/2602.15763)、[Nemotron-Cascade 2（3 月）](https://arxiv.org/pdf/2603.19220)、[DeepSeek-V4（4 月）](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) 和 [Kimi K3（7 月）](https://arxiv.org/pdf/2607.24653)：
  - **终局整合**（MiMo-V2-Flash、GLM-5、Kimi K3）：把 MOPD 作为后训练的最后一步。
  - **管道中段稳定化**（Nemotron-Cascade 2）：把 MOPD 作为 RL 专项化阶段之间的遗忘恢复步骤。
  - **规模化训练体制**（DeepSeek-V4）：全词表 logits、10+ 个教师、为教师调度和容错 rollout 专门构建的基础设施。
  - **领域 × 推理强度路由**（Kimi K3）：九个 RL 专家，横跨三个领域和三个推理强度等级，使用裁剪过的采样 token OPD 奖励。

在快速介绍完 GRPO → OPD 入门之后，我们会逐一解读每家，并讨论哪些已经收敛、哪些仍有分歧、以及下一步会怎样。

### 背景

**原始 GRPO**

GRPO 定义如下待最小化的损失：

$$
\small{
\begin{align*}
% \mathcal{J}_{{\text{GRPO}}}(\theta) &= 
-\mathbb{E}_{
% x \sim \mathcal{D}, 
\{y_i\}_{i=1}^G \sim \pi_{\textcolor{red}{\text{infer}}}(\cdot \mid x; \theta_{\rm old})} \left[ 
\frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \Big[
\min \left( r_{i,t}
\textcolor{purple}{\widehat{A}_{i,t}}, \text{clip} \left( r_{i,t}, 1 - \varepsilon, 1 + \varepsilon \right) \textcolor{purple}{\widehat{A}_{i,t}} \right) 
\Big]
\right]
\end{align*}
}
$$

其中，PPO 式的逐 token 重要性采样比 $r_{i,t}(\theta) =
\frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}
{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$。

组内相对优势 $\textcolor{purple}{\widehat A_{i,t}}$ 定义为：

$$
\textcolor{purple}{\widehat A_{i,t}} = 
\frac{R_i − \text{mean}(R_1, . . . , R_G)}
{\text{std}(R_1, . . . , R_G)}
$$

其中 $R_i$ 是组内第 $i$ 个 rollout 的结果奖励（outcome reward）。

> **注：** 不失一般性地，本文为清晰起见沿用原始 GRPO 目标。不过，GRPO 的常见最佳实践（例如在优势估计中不使用标准差、不同的长度归一化方式）都可以轻松套用。

#### 从 GRPO 到 OPD

只需把 GRPO 中的优势项替换为学生策略与教师策略之间的反向 KL 散度，即可得到 OPD 训练损失：

$$
\textcolor{purple}{\widehat A_{i,t}} = \text{sg}\left[
\log \frac{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} | x, y_{i,<t} ; \theta_\text{teacher})}
{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} | x, y_{i,<t} ; \theta)}
\right]
$$

其中 $\text{sg}(\cdot)$ 是 stop-gradient（停止梯度）算子。由于优势现在来自教师的分布而非组内基线，就不再需要为每个 prompt 采样多条样本来计算相对优势，因此把组大小（group size）设为 1 既合法又吞吐最优。

具体来说：当教师给某个采样 token 的概率高于学生时，优势为正，梯度推动学生上调该 token 的权重；当教师给的概率较低时，梯度则把它往下压。教师扮演的是一个稠密的、逐 token 的奖励。

**为什么用反向 KL？**

> **TL;DR：** 前向 KL 会把学生的概率质量摊平到教师的所有模式上（平滑但不够聚焦）；反向 KL 则把它集中到主导模式上（更锐利，偶尔过度自信）。对于真实文本生成这种多峰分布，反向 KL 的 mode-seeking 行为是更安全的默认选择。

反向 KL 天然契合 OPD，因为它允许从学生策略中采样：

$$
\text{KL}[
\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student}) ||
\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})
]  = \mathbb{E}_{y \sim  \pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})}
[\log
\frac{\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})}{\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})}
]
$$

另一方面，前向 KL $\text{KL}[\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})|| \pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})]$ 是（离线）序列知识蒸馏的标准目标。

![前向 KL 与反向 KL 的训练动态对比](images/f01b28b3-8fab-4766-ad4e-117441706f00_image.png)

这种目标差异也导致不同的训练动态（见左图）。前向 KL 是 **mean-seeking** 的：它迫使 $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ 覆盖 $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$ 的所有模式。对于两种分布模式都很少的简单任务，它确实是常见选择；但许多真实任务通常要复杂得多，最小化前向 KL 会导致 $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ 给 $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$ 的空隙区域分配不合理的高概率，从而产生极不可能的样本。

另一方面，反向 KL $\text{KL}[
\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})
||
\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})
]$ 是 **mode-seeking** 的：它鼓励 $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ 给 $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$ 的主要模式以高概率，给空隙区域以低概率。这使得反向 KL 成为 OPD 中的典型选择。我们建议读者参考 MiniLM，其中提供了详细的讨论和对比结果。

#### 训练-推理差距：IcePop

训练引擎和推理引擎对同一输入往往产生不同的 logits，原因在于 kernel 不同、batch 不变量差异等。在 MoE RL 中，由于还要加上专家路由的非确定性，这种差距进一步扩大。IcePop 通过屏蔽掉 train/infer 概率比落在容差带 $[\alpha, \beta]$ 之外的 token 来解决这个问题，直接丢弃最嘈杂的更新。

带掩码的 OPD/GRPO 目标于是变为：

$$
\small{\begin{align*}
% \mathcal{J}_{{\text{IcePop}}}(\theta) &= 
-\mathbb{E}_{
% x \sim \mathcal{D}, 
\{y_i\}_{i=1}^G \sim \pi_{\textcolor{red}{\text{infer}}}(\cdot \mid x; \theta_{\rm old})} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \mathcal{M}\Bigl(\frac{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} \mid x, y_{i,<t};\theta_{\text{old}})}{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} \mid x, y_{i,<t}; \theta_{\mathrm{old}})}; \alpha, \beta\Bigr) 
%\right. \\ &\left. \qquad \qquad \qquad \qquad \quad \qquad 
\cdot \min \left( r_{i,t}
\textcolor{purple}{\widehat A_{i,t}}, 
\text{clip} \left( r_{i,t}, 1 - \varepsilon, 1 + \varepsilon \right) \textcolor{purple}{\widehat A_{i,t}} \right) \right]
\right] &\end{align*}}
$$

其中 $\mathcal{M}(\cdot; \alpha, \beta)$ 是掩码函数。在不匹配较大的情形下，它会放弃所有嘈杂的更新。注意，本文将要覆盖的四个模型中有三个（MiMo-V2-Flash、GLM-5 和 Nemotron-Cascade 2）明确提到在训练目标中采用了 IcePop。

#### 近期基础模型中的 MOPD 设置

下表从五个维度总结了这五个模型在 OPD 采用上的差异：学生由哪个 checkpoint 初始化、教师池如何组装、prompt 从哪里采样、MOPD 插在管道的哪个位置、以及确切的优势估计器。本文其余部分将沿这条分类法逐一展开。

| 教师组成 (Teachers) | 管道位置 (Stage) | 叠加 ORM 优势? (Adv.+ORM?) | 学生初始化 (Student init) | Prompt 来源 (Prompts) | 模型 (Models) |
|---|---|---|---|---|---|
| SFT 与 RL checkpoint + Self（学生自身作教师） | 终局 | 是 | 通用 SFT checkpoint | 未说明 | [MiMo-V2-Flash（2026 年 1 月）](https://arxiv.org/pdf/2601.02780) |
| SFT 与 RL checkpoint | 终局 | 否 | 后 RL checkpoint | 各教师对应的 RL 训练集 | [GLM-5（2026 年 2 月）](https://arxiv.org/pdf/2602.15763) |
| SFT 数学教师 + RLHF 教师 + 多领域 RL 教师 | 中段 | 否 | 多领域 RL 之后的 checkpoint | RLHF / IF-RL / 多领域 RL 池 + AceReason-Math | [Nemotron-Cascade 2（2026 年 3 月）](https://arxiv.org/pdf/2603.19220) |
| 10+ 个 RL 专家 | 终局 | 否 | 大概率是 SFT | 未说明 | [DeepSeek-V4（2026 年 4 月）](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) |
| 9 个 RL 专家：3 领域 × 3 推理强度 | 终局 | 否；使用裁剪的 OPD 奖励 | 未说明 | 未说明；每次查询采样领域与强度 | [Kimi K3（2026 年 7 月）](https://arxiv.org/pdf/2607.24653) |

### MiMo-V2-Flash 与 GLM-5：终局能力合并与恢复

#### 总览

![MiMo-V2-Flash 的混合来源教师池架构](images/d9cb0563-07b9-45c4-a999-14e91e7ff265_image.png)

**MiMo-V2-Flash：混合来源教师池。** MiMo-V2-Flash 从通用 SFT checkpoint 出发，从整个后训练管道中组装教师：领域专用 SFT 模型、RL 训练出的专家、以及学生模型自身（"Self"）。

> **注：自我蒸馏。** 具体地，"Self" 是学生在 MOPD 开始时的快照——一个固定、稳定的参考分布。在 SFT/RL 教师把学生推向陌生领域的那些 token 上，向 Self 蒸馏可以防止灾难性漂移。

> **注：教师路由。** 每个 prompt 带一个领域标签，确定性地选中单个教师；逐 token 的优势都针对这一个教师计算。因此多教师聚合是隐式的：它通过样本级的领域混合实现，而不是逐 token 的集成。这里的"多教师"框架反映的是学生所要对抗的教师**池**，而非逐 token 的加权组合。

作为终局阶段的步骤，MOPD 在这里同时承担两项工作：跨异构教师类型的能力合并，以及针对领域专用 SFT 和 RL 引入的过度专项化做稳定化。为了进一步把学生与任何一个单独教师的缺陷解耦，MiMo-V2-Flash 还在 OPD 信号之上插值了一个结果奖励优势，我们将在下一小节讨论。

**GLM-5：阶段终结教师。** GLM-5 从一条顺序的 Reasoning → Agentic → General RL 管道所产出的最终后 RL checkpoint 出发。它把每个前序阶段的终结 checkpoint 作为教师。Prompt 取自各教师自己的 RL 训练集，因此教师路由是隐式的：每个 prompt 都与之最初训练它的那个阶段配对。与 MiMo 的混合类型教师池不同，GLM-5 的教师共享血统，唯一的区别是从管道中取出的**时间点**不同。因此 MOPD 在这里扮演的角色略有不同：它主要用于**能力恢复**，而非跨领域教师的能力合并。优势项保持为纯反向 KL 的 OPD。

![GLM-5 的阶段终结教师](images/9ef272c4-392e-4729-ad80-54f229fe1e7a_image.png)

总之，两个模型都把 OPD 放在后训练的最后阶段，但在两个具体方面有区别。第一，**教师组成**：MiMo-V2-Flash 根据 prompt 的领域，把每个 prompt 确定性地路由到几种教师类型之一（SFT、RL 专家或 Self）；GLM-5 则把每个前序后训练阶段的终结 checkpoint 作为教师，prompt 取自该阶段的 RL 训练集。第二，**给 OPD 损失叠加什么**：MiMo 在反向 KL 之上加了一个缩放的结果奖励优势（将在下一小节介绍），而 GLM-5 使用纯反向 KL 的 OPD。

#### 超越教师

**与结果奖励的插值。** 纯 OPD 的一个局限是：学生被优化去匹配教师的逐 token 分布，而不是直接优化任务成功率。当教师很强时，稠密的逐 token 监督是一种优点；但纯粹的模仿也会传播教师的错误、风格偏见和次优的推理模式。

MiMo-V2-Flash 通过把稠密 OPD 优势与一个来自结果奖励模型（ORM）的优势结合起来解决这个问题。最终优势为：

$$
\begin{align*}
\textcolor{purple}{\widehat A_{i,t}} &=
{\textcolor{purple}{\widehat A_{i,t}^\text{OPD}}} + \alpha {\textcolor{purple}{\widehat A_{i,t}^\text{ORM}}}
% \\
% &= \text{sg}\left[
% \log \frac{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} | x, y_{i,<t} ; \theta_\text{teacher})}
% {\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} | x, y_{i,<t} ; \theta)}
% \right] 
% + \alpha 
% \frac{R_i − \text{mean}(R_1, . . . , R_G)}
% {\text{std}(R_1, . . . , R_G)}
\end{align*}
$$

这里 $\alpha$ 用来缩放结果奖励优势相对 OPD 对数比的权重。论文没有报告它的取值或敏感性，因此稠密模仿与结果监督之间的权衡是隐式留白的。

> **注：什么是 $\hat{A}^\text{ORM}$？** 论文把结果奖励项泛泛地写作 $\hat{A}^\text{ORM}$，即"由 ORM 计算的优势，包括 GRPO"。GRPO 是一种自然的实例化，但它增加了复杂性：它需要每个 prompt 有 $G > 1$ 条 rollout 来计算组基线，这引出一个悬而未决的问题——这些 rollout 是否也用于计算 OPD 对数比，还是 OPD 在独立的 $G = 1$ rollout 上计算？其它 ORM 实例化（例如 PPO 中学习到的标量奖励减去值基线）则全程保持 $G = 1$。论文没有说明它用的是哪种。

不过，下面这张 MOPD 与不含 ORM 的 MOPD 消融对比图确实显示 ORM 项有非平凡的贡献：

![MOPD 与去掉 ORM 项的 MOPD 消融对比](images/65d8b3fd-7b2e-4b0f-a555-21d28c161063_c29cdfca-991f-4dc4-ba45-de2e055b0589.png)

看待 MiMo 设计的一个有用的方式是：它把 OPD 作为主要的稠密监督，同时把结果奖励用作一个外部的、矫正性的信号。这让学生摆脱了任何一个单独教师的天花板。实证上，组合优势让学生能在多个基准上超过教师的准确率。

**与奖励外推的联系。** "超越教师模仿"这一问题在 ExOPD 中被独立研究过，它采取了一种相关但不同的路径。ExOPD 引入了一个额外的参考模型——在实践中是 RL 之前的学生/教师 checkpoint。它度量教师与参考之间的差值（teacher-reference delta），并沿着"教师偏离参考"的方向外推，从而超越教师。

从学习目标的角度看，MiMo-V2-Flash 结合了教师模仿与结果奖励，而 ExOPD 结合的是模仿与教师-参考差值。信号不同，但结构性配方是相同的：以 OPD 作为稠密模仿的核心，然后加一个缩放的矫正项。矫正信号的选择反映了你更信任什么（可验证的奖励 vs. 教师的改进轨迹）。

#### 谁是最好的教师？

![最佳教师统计图](images/6bc43e48-0dd4-4642-a72f-d91aa5adc7b6_02db4e21-5bcf-474c-bd43-23aad2b7c918.png)

在 12 项基准任务中，RL、Self 和 SFT 分别是最好的教师，各占 6、5 和 1 项。这揭示了一些有趣的模式。

首先，RL 教师在可验证奖励的基准上占据主导（数学、代码、推理），而 Self 在那些 SFT/RL 教师更容易扭曲校准的宽泛/开放式任务上胜出。

另外，MOPD 的学生在 12 项任务中的 8 项上超过最好的教师（最大增益：Arena-Hard Hard Prompt 上 +4.1），在 4 项上不如（最大损失：BrowseComp 上 −6.3，而那里 SFT 是最好的教师）。

> **注：** 需要说明的是，论文并没有说最终 MOPD 用的是每个基准上表现最好的那个教师。那是一种合理的解读，但未得到确认。

这一点很重要，因为**最好的独立教师 ≠ 最好的蒸馏教师**。更高的基准分数可能伴随着更差的校准、在学生 rollout 上更差的 log-prob 支撑、更差的逐 token 指导，或分布/风格不匹配。OPD 关心的是教师在学生在线采样的样本上的条件分布，而不仅仅是教师最终的任务准确率。我们建议读者参考最近的一篇分析文章了解细节。

### Nemotron-Cascade 2：训练中段稳定化

Nemotron-Cascade 2 的一个关键观察是：随着训练环境数量的增加，会出现能力漂移，包括：
  - **非数学 RLVR → 数学推理**：某些 RLVR 训练常常降低模型熵并缩短推理痕迹，从而可能对数学推理性能产生负面影响；以及
  - **RLHF → IF**：面向 RLHF 的优化可能会部分牺牲指令跟随行为。

MiMo-V2-Flash 和 GLM-5 把 MOPD 放在管道末端作为整合步骤，而 Nemotron-Cascade 2 把它插入管道中段作为稳定化步骤。其角色发生了转变：不是在最后做一次合并或恢复，而是把 MOPD 作为专项化阶段之间的周期性重锚点。

![Nemotron-Cascade 2 的级联 RL 管道中插入 MOPD](images/e6c276b5-c259-403d-aee3-ddc44e128bb2_c11e3ef3-9491-4e55-b877-aad5aace605d.png)

在 Nemotron 的级联 RL 管道中，每个下游阶段都可能使更早建立的能力发生回退——数学推理在指令跟随 RL 中丢失、指令跟随在 RLHF 中丢失。把 MOPD 作为管道中段的重置，会在进一步专项化之前把学生重新锚定到每个能力最强的 checkpoint 上，从而使后续阶段在一个均衡的策略之上训练。

#### MOPD 之前的多领域 RL

作为 MOPD 的基础，Nemotron-Cascade 2 先做多领域 RL，覆盖三种能力：STEM 领域的多项选择问答（55%）、agentic 工具调用（30%）、以及指令跟随的结构化输出（15%）。

作者选择把这些领域合并到单个多领域 RL 阶段，主要有两个原因：
  - 第一，在混合领域上训练时，没有观察到任何评测基准的性能下降；相反，模型在 MMLU-Pro、𝜏-Bench 和 IF-Bench 等基准上表现出持续改进。
  - 第二，这些数据集的响应长度和验证时间相近，最大程度减少了因等待更长生成或更慢环境验证而造成的训练低效。

#### MOPD 实现

在主实验中，Nemotron-Cascade 2 使用三个教师，每能力一个：数学教师（SFT 初始化）、RLHF 教师（来自 RLHF 阶段的帮助性/安全性对齐）、以及多领域教师（IF-RL + 多领域 RL 的 checkpoint）。

> **注：** Nemotron 的数学教师就是 SFT 初始化本身，而不是数学专项化的 RL checkpoint。团队仅依靠精选的 SFT 数据来提供数学信号。这是一个刻意的选择：当 SFT 数据质量足够高时，进一步的数学 RL 反而有缩短推理痕迹的风险（这正是论文自己标注的回退模式）。

总体而言，教师 checkpoint 直接选自 Cascade RL 管道——为每个基准类别挑选最强的验证 checkpoint。这样无需引入外部模型家族，就能轻松组装出一个能力多样的教师池。

Prompt 从 RL 训练数据池（RLHF、IF-RL 和多领域）以及数学任务的 AceReason-Math 中采样。与 MiMo-V2-Flash 类似，Nemotron-Cascade 2 也应用了 IcePop 式的截断重要性加权来应对训练-推理不匹配。

#### 训练效率上的收益

MOPD 在实践中具有显著更高的样本效率和步数效率。从同一初始 checkpoint 出发，MOPD 在 AIME25 上明显比 GRPO 更快达到教师级性能（左图），并且在 ArenaHard v2 上用远更少的步数超过 RLHF（右表）。

![AIME25 上 MOPD 与 GRPO 的效率对比](images/467f6b02-f249-48b5-b8d0-f63cff3f2ccb_image.png)

![ArenaHard v2 上 MOPD 与 RLHF 的步数对比](images/ac1056c2-9b53-4b45-9462-53ae33d7ae15_image.png)

### DeepSeek-V4：用更好的基础设施规模化 MOPD

DeepSeek-V4 独立训练领域专家，使用领域专用 SFT + RL（GRPO）。这与其它三份报告略有不同——后者的领域教师由 {SFT, RL, Self} 模型的混合构成，且都能追溯回通用 SFT 的初始 checkpoint。

教师组成大多是一个经验性的选择。真正让 DeepSeek-V4 的 OPD 与众不同的是它在两个维度上的规模，而这两点合在一起就要求专门构建的基础设施：
  1. **全词表 logit 蒸馏**：先前的 OPD 式实现往往只在采样的 token 上估计 KL。那样更便宜，但梯度方差高，可能引起不稳定。因此他们在计算反向 KL 时保留了完整的 logit 分布。
  2. **MOPD 中的教师数量**：用 10 多个教师模型来蒸馏一个学生。这 10+ 个教师横跨至少四个领域（数学、代码、agent、指令跟随），其中一些领域还进一步按三种推理强度模式（Non-think、Think High、Think Max）拆分，每种模式都作为独立的专家、用各自的 RL 配置来训练。

这些规模因素，再加上模型大小（DeepSeek-V4-Pro 有 1.6T 参数、49B 激活参数）和上下文长度（1M token），给基础设施栈带来了一系列新挑战。接下来我们介绍它们。

#### 高效的教师调度

**挑战** 采用全词表多教师 OPD 时有两个主要的显存挑战。第一，教师很多。DeepSeek 表示其框架支持几乎无上限的教师数量，且每个教师都可能非常大。

第二，全量 logits 巨大。当词表大小超过 10 万时，logits 的规模是 num_tokens × vocab_size。对于长序列，朴素地为每个 token、每个教师存下完整的教师 logits 会迅速爆炸。

为了应对这两个挑战，DeepSeek 在其基础设施中做了一系列改进。

![DeepSeek-V4 的教师调度与数据处理基础设施](images/e1e516fe-d1cd-4490-98d3-b1ba98758ae2_image.png)

**题外话：推理前向用 FP4。** 虽然与 OPD 无关，但 DeepSeek-V4 的 FP4（MXFP4）量化值得一提：它应用于所有仅推理的前向传播，包括教师和参考。训练步骤则通过无损的 FP4→FP8 反量化保持在 FP8，反向传播管道不变。这在 OPD 中至关重要，因为每个 batch 可能要触发 10+ 次教师前向传播。

#### 正确且高效的恢复：可抢占、容错的 rollout 服务

DeepSeek 使用可抢占式调度器：任何运行中的任务都可能被抢占。在大规模下，硬件故障也很常见。

对于常规监督训练，失败的 mini-batch 通常可以重试。对于 OPD/RL rollout，情况要微妙得多。模型采样的是随机轨迹。如果恢复时使用全新的随机性，你采样的就是一条新轨迹，在线训练分布就会漂移。

例如，如果一个长生成被打断，而你用全新随机性从头重启，你并不是在继续同一条样本，而是在抽取一条新的。这会带来长度偏差：
  - 短补全更可能在被打断前完成。
  - 长补全更可能被打断。
  - 如果被打断的补全被重新采样，长样本就会被更频繁地替换。

这会使被接受的样本分布偏向更短的输出。由于这种长度偏差，从头重新生成未完成的请求在数学上是不正确的。

**方案** DeepSeek 实现了一个逐 token 粒度的 Write-Ahead Log（WAL，预写日志）：每当生成一个新 token，它就立即追加到该请求的 WAL 中。在抢占期间，推理引擎暂停并保存未完成请求的 KV cache。恢复时，系统从持久化的 WAL 和保存的 KV cache 继续解码。如果发生致命的硬件错误，它可以在持久化的 WAL token 上重跑 prefill 来重建 KV cache。

假设模型开始生成：A B C D E F。由于集群故障，任务在生成完 A B C 之后被抢占。WAL 帮助把 A B C 持久化到日志中，并恢复或重建其 KV cache。生成可以从 C 继续。这样就保住了原始样本的身份。

> **注：**
>   - 如果推理栈是 batch 不变且确定性的，使用相同种子做确定性再生可以修复正确性。但那仍然需要从头重跑解码，所以效率不如 WAL。
>   - 在之前的一篇文章中，我们讨论过异步 RL 中的抢占与恢复。需要强调的是，带 WAL 的抢占并非特别为异步 RL 和训练速度设计，而是为了在故障下保证正确性。

**扩展到 Agentic OPD/RL** 对于 agentic 任务，rollout 除了模型生成的 token 之外，还包含环境转移。如果环境转移不可复现，OPD 数据就被污染了：学生可能在那些在原始环境状态下本不会发生的轨迹上被训练。

DeepSeek 在一个单独的 DeepSeek Elastic Compute（DSec）中处理 agentic 任务的容错。具体地，DSec 为每个沙箱维护一份全局有序的轨迹日志，记录每次命令调用及其结果。恢复时，它可以通过重放已缓存的结果来快进，而不是重跑命令。这样就避免了重新执行非幂等操作带来的错误，并实现了确定性重放。这就是环境（沙箱）版的 token WAL。

#### 高效的全局规划：元数据与逐 token 载荷解耦

OPD 既需要全局规划，也需要逐 token 的训练数据。全局规划要回答：
  1. 如何打乱样本？
  2. 如何打包变长序列？
  3. 哪些样本用哪个教师？

这些任务不需要笨重的逐 token 载荷（例如 token id、注意力掩码、教师隐状态等）——尤其是在全词表 OPD 加上百万 token 上下文的场景下，这些字段会变得极其巨大。如果只是为了打乱或打包数据就把所有样本的所有重字段都加载进来，内存压力会非常巨大。

为避免这一点，DeepSeek-V4 把元数据加载（轻量，用于全局规划）与逐 token 载荷（笨重，用于实际训练）分离开来，如下表所示：

| 用途 | 包含内容 | 类别 | 轻量 / 笨重 |
| 规划 | • 样本 id、长度、教师 id、领域、偏移量、打包元数据 | 元数据 | 轻量 |
| 训练 | • tokens、注意力掩码、损失掩码、logprobs、教师隐状态、可能还有奖励或优势 | 逐 token 载荷 | 笨重 |

具体地，元数据为整个 rollout 数据集加载，用来做全局打乱和打包布局计算。笨重的逐 token 字段通过共享内存的数据加载器加载，避免节点内的重复拷贝。这些笨重字段在 mini-batch 消费完之后立即释放。

### Kimi K3：跨领域与推理强度的蒸馏

[Kimi K3](https://arxiv.org/pdf/2607.24653) 遵循一条清晰的三阶段后训练管道：SFT 建立基线 agent 策略，RL 产出专项化专家，MOPD 把专家整合成统一模型。

Kimi K3 的独特之处在于它的教师池沿两个维度变化。团队为三个宽泛的领域训练专家：
  - **通用任务**：通用经验、视觉、推理、忠实性、搜索和知识工作
  - **通用 agent**：长程助手任务、深度研究、段落级写作
  - **编码 agent**：软件工程、编码经验、内核任务和 web 开发

每个领域以三种推理强度训练：低、高、最大，共产生九个教师。在 MOPD 期间，训练过程采样一个领域和一个强度等级，然后把样本路由到对应的教师。

Kimi K3 使用常见的采样 token OPD 信号：所选教师与学生之间的 stop-gradient 对数概率比。它还把这个奖励裁剪到一个固定范围，防止特别大的师生分歧产生极端更新。这与 MiMo-V2-Flash、GLM-5 和 Nemotron-Cascade 2 使用的 IcePop 式 train/inference 比掩码是不同的稳定化机制。

有两个实现选择特别有趣。第一，团队实验了更细粒度的 top-k 蒸馏目标，但在收敛速度或最终性能上都没有发现明显改进。在他们的设定下，更便宜的采样 token 信号就足够了。第二，稠密的 OPD 奖励直接融入 Kimi 现有的 RL 框架，包括长程 agentic 任务的部分 rollout 训练。

概念上，Kimi K3 扩展了 MOPD 的"能力合并"解读。它的教师不仅仅按领域专项化：它们还编码了不同的测试时计算策略。因此 MOPD 同时整合了**能力**及其**推理预算**。

### 总结

**收敛。** 这五份前沿报告跨越了差异极大的模型：309B–2.8T 参数、32k–1M 上下文、从 agent 优先到数学优先。然而它们落在了惊人一致的 OPD 核心上。所有报告都以"学生 rollout 上的反向 KL"作为核心损失，都采用多教师框架，其中五分之三明确采用了 IcePop 式的训练/推理不匹配缓解。

这种收敛值得注意，因为其底层动机各不相同：跨异构专家做能力合并（MiMo-V2-Flash、DeepSeek-V4、Kimi K3）对比跨顺序 RL 阶段做遗忘恢复（GLM-5、Nemotron-Cascade 2）。反向 KL OPD 被证明对两者都是正确的原语。

**分歧。** 在算法下游，有一些有趣的差异：
  - **教师组成**：MiMo-V2-Flash 混搭教师类型（SFT、RL 专家、Self）；GLM-5 串联阶段（每个前序后训练阶段的终结 checkpoint）；Nemotron-Cascade 2 混搭能力（数学-作为-SFT 初始化、RLHF 教师、多领域 RL 教师）；DeepSeek-V4 拼数量（10+ 个 RL 专家，无纯 SFT、无 Self）；Kimi K3 把九个 RL 专家组织成一个三领域 × 三强度的网格。
  - **管道中的位置**：MiMo-V2-Flash、GLM-5、DeepSeek-V4 和 Kimi K3 在最后跑 MOPD 作为终局整合。Nemotron-Cascade 2 在管道中段跑它，作为专项化阶段之间的稳定化点。这个选择反映的是：你是最后做一次遗忘恢复，还是持续地重置漂移。
  - **给 OPD 信号叠加什么**：MiMo-V2-Flash 加了一个缩放的 ORM 优势；Kimi K3 裁剪采样 token 对数比，并报告 top-k 目标没有明显收益；GLM-5 和 Nemotron-Cascade 2 保留采样 token OPD 信号并加 IcePop 式不匹配缓解；DeepSeek-V4 使用全词表反向 KL。
  - **工程规模**：只有 DeepSeek-V4 把规模推进到了需要专门基础设施的领域：全词表教师 logits、10+ 个教师、1.6T 参数、1M token 上下文。另外四家把 OPD 当作现有 RL 基础设施上相对轻量的叠加层。

最后，我们想强调几个未来研究方向：
  - **扩展教师数量和教师规模。** DeepSeek-V4 证明了在正确的基础设施下，10+ 个万亿参数教师是可行的。但每增加一个教师的边际收益是持续增长还是会饱和，尚不可知。
  - **黑盒蒸馏。** 四份报告都依赖教师的 logit 访问权。只从 API 级教师（只能看到采样的 token）蒸馏，会打开一个不同的设计空间。
  - **教师-学生共同进化。** 被蒸馏的学生重新进入专家训练，在外循环中产出更强的教师。计算成本相当可观；跨代的增益是复利增长还是逐渐衰减，是一个值得用实验回答的问题。
