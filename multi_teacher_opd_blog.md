# Multi-Teacher On-Policy Distillation: A New Post-Training Primitive

> 原文抓取自 https://yumoxu.notion.site/multi-teacher-on-policy-distillation
> 作者: Yumo Xu | 日期: 2026 年 4 月 29 日（2026 年 7 月 29 日更新）

---

Yumo Xu | [Website](https://yumoxu.notion.site/) | [X](https://x.com/yumo_xu) | [LinkedIn](https://www.linkedin.com/in/yumo-xu/)
April 29 2026

> **Note:** 
Update — July 29, 2026: We’re glad to see that [Kimi K3](https://arxiv.org/pdf/2607.24653) also adopts multi-teacher on-policy distillation. This post has been updated with details of its nine-teacher, domain × reasoning-effort setup.

### Intro: Why OPD?
Modern post-training has a see-saw problem: Math RLVR shortens reasoning traces and hurts open-ended writing. RLHF buys preference alignment at the cost of strict instruction following. Tool-use RL drifts away from STEM benchmarks. When every specialization stage trades against the others, shipping one model that holds onto everything becomes difficult.
On-policy distillation (OPD) has emerged as a standard fix. The idea: sample trajectories from the student, then match a teacher's distribution along those rollouts via reverse KL. You get dense, token-level supervision that drops into a GRPO-style training loop almost unchanged. The natural extension is multi-teacher OPD (MOPD): make each capability's strongest checkpoint a teacher and let the student absorb them all at once. Teachers usually share a tokenizer and lineage with the student, so the engineering overhead stays small.
This post walks through five 2026 frontier reports that all converge on MOPD but deploy it differently: [MiMo-V2-Flash (Jan)](https://arxiv.org/pdf/2601.02780), [GLM-5 (Feb)](https://arxiv.org/pdf/2602.15763), [Nemotron-Cascade 2 (Mar)](https://arxiv.org/pdf/2603.19220), [DeepSeek-V4 (Apr)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf), and [Kimi K3 (Jul)](https://arxiv.org/pdf/2607.24653):
  - Final-stage consolidation (MiMo-V2-Flash, GLM-5, Kimi K3): MOPD as the last step of post-training.
  - Mid-pipeline stabilization (Nemotron-Cascade 2): MOPD as a forgetting-recovery step between RL specialization stages.
  - Scaled-up training regime (DeepSeek-V4): full-vocabulary logits, 10+ teachers, purpose-built infra for teacher scheduling and fault-tolerant rollouts.
  - Domain × reasoning-effort routing (Kimi K3): nine RL experts spanning three domains and three reasoning-effort levels, with a clipped sampled-token OPD reward.
After a quick GRPO → OPD primer, we'll go through each in turn and discuss what’s converged, what diverged, and what’s ahead.

### Background
Original GRPO 
The GRPO defines the following loss to minimize:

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
where the PPO-like importance sampling ratio per token $r_{i,t}(\theta) =
\frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}
{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$. 
Group-relative advantage per token $\textcolor{purple}{\widehat A_{i,t}}$ is defined as:

$$
\textcolor{purple}{\widehat A_{i,t}} = 
\frac{R_i − \text{mean}(R_1, . . . , R_G)}
{\text{std}(R_1, . . . , R_G)}
$$
where $R_i$ is the outcome reward for the $i$th rollout in a group.

> **Note:** 
Note: Without losing generality, in this post we stick to the original GRPO objective for clarity. Nevertheless, common best practices of GRPO such as not using standard deviation in advantage estimation, and different length norm can be easily applied.

#### From GRPO to OPD
We can obtain the OPD training loss via simply replacing the advantage term in GRPO with the reverse KL divergence between the student policy and teacher policy:

$$
\textcolor{purple}{\widehat A_{i,t}} = \text{sg}\left[
\log \frac{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} | x, y_{i,<t} ; \theta_\text{teacher})}
{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} | x, y_{i,<t} ; \theta)}
\right]
$$
where $\text{sg}(\cdot)$ is a stop-gradient operator. Because the advantage now comes from the teacher's distribution rather than from a group baseline, there's no need to roll out multiple samples per prompt to compute relative advantage. Setting group size to 1 is therefore both valid and throughput-optimal.
Concretely, when the teacher assigns higher probability than the student to a sampled token, the advantage is positive and the gradient pushes the student to upweight that token; when the teacher assigns lower probability, the gradient pushes it down. The teacher acts as a dense, per-token reward.
Why reverse KL?

> **Note:** 
TL;DR: forward KL spreads the student's mass across all teacher modes (smooth but unfocused); reverse KL concentrates it on the dominant modes (sharper, occasionally over-confident). For the multimodal distributions of real text generation, the mode-seeking behavior of reverse KL is the safer default.
Reverse KL  naturally fits OPD, as it allows sampling from student policy: 

$$
\text{KL}[
\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student}) ||
\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})
]  = \mathbb{E}_{y \sim  \pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})}
[\log
\frac{\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})}{\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})}
]
$$
On the other hand, forward KL divergence $\text{KL}[\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})|| \pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})]$ is a standard objective for (off-policy) sequence knowledge distillation. 

![forward vs reverse KL training dynamics](images/f01b28b3-8fab-4766-ad4e-117441706f00_image.png)
This objective difference also leads to different training dynamics (see Figure on the left). Forward KL is mean-seeking: it forces $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ to cover all modes of $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$. While it is a common choice for simple tasks where both distributions have few modes, many real-world tasks are typically much more complex, and minimizing forward KL divergence causes $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ to assign unreasonably high probabilities to the void regions of $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$ and produces very unlikely samples. 
On the other hand, reverse KL divergence $\text{KL}[
\pi_{\textcolor{red}{\text{infer}}}(\theta_\text{teacher})
||
\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})
]$  is mode-seeking: it encourages $\pi_{\textcolor{blue}{\text{train}}}(\theta_\text{student})$ to assign high probability to the major modes $\pi_{\textcolor{red}{\text{inf}}}(\theta_\text{teacher})$ and low probabilities to the void regions. This makes reverse KL divergence the typical choice in OPD. We refer readers to MiniLM which provides detailed discussions and comparison results.

#### Train-inference gap: IcePop 
Training and inference engines often produce different logits for the same input, due to different kernels, batch invariance, etc. The gap widens in MoE RL accounting for additional factors such as expert routing nondeterminism. IcePop addresses this by masking out tokens whose train/infer probability ratio falls outside a tolerance band $[\alpha, \beta]$, dropping the noisiest updates entirely.
The masked OPD/GRPO objective then becomes:

$$
\small{\begin{align*}
%\mathcal{J}_{{\text{IcePop}}}(\theta) &= 
-\mathbb{E}_{
% x \sim \mathcal{D}, 
\{y_i\}_{i=1}^G \sim \pi_{\textcolor{red}{\text{infer}}}(\cdot \mid x; \theta_{\rm old})} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \mathcal{M}\Bigl(\frac{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} \mid x, y_{i,<t};\theta_{\text{old}})}{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} \mid x, y_{i,<t}; \theta_{\mathrm{old}})}; \alpha, \beta\Bigr) 
%\right. \\ &\left. \qquad \qquad \qquad \qquad \quad \qquad 
\cdot \min \left( r_{i,t}
\textcolor{purple}{\widehat A_{i,t}}, 
\text{clip} \left( r_{i,t}, 1 - \varepsilon, 1 + \varepsilon \right) \textcolor{purple}{\widehat A_{i,t}} \right) \right]
\right] &\end{align*}}
$$
where $\mathcal{M}(\cdot; \alpha, \beta)$ is the masking function. This forgoes all noisy updates in cases where the mismatch is large. Note that three out of the four models (MiMo-V2-Flash, GLM-5 and Nemotron-Cascade 2) that we will cover in this blog explicitly mentioned the adoption of IcePop in their training objective.

#### MOPD setup in recent foundation models
The table below summarizes the differences among the five recent models regarding their OPD adoption, along five axes: which checkpoint initializes the student, how the teacher pool is assembled, where the prompts are sampled, where MOPD slots into the pipeline, and the exact advantage estimator. The rest of this post walks through each along this taxonomy.
| Teachers | Stage | Adv.+ORM? | Student init | Prompts | Models |
|---|---|---|---|---|---|
| SFT and RL checkpoints + Self (student-as-teacher) | Final | Yes | General SFT checkpoint | Not specified | [MiMo-V2-Flash (Jan 2026)](https://arxiv.org/pdf/2601.02780) |
| SFT and RL checkpoints | Final | No | Post-RL checkpoint | Corresponding teachers’ RL training sets | [GLM-5 (Feb 2026)](https://arxiv.org/pdf/2602.15763) |
| SFT math teacher + RLHF teacher + multi-domain RL teacher | Intermediate | No | Post-Multi-domain-RL checkpoint | RLHF / IF-RL / multi-domain RL pools + AceReason-Math | [Nemotron-Cascade 2 (Mar 2026)](https://arxiv.org/pdf/2603.19220) |
| >10 RL specialists | Final | No | Likely SFT | Not specified | [DeepSeek-V4 (April 2026)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) |
| 9 RL experts: 3 domains × 3 reasoning-effort levels | Final | No; clipped OPD reward | Not specified | Not specified; domain and effort are sampled per query | [Kimi K3 (Jul 2024)](https://arxiv.org/pdf/2607.24653) |

### MiMo-V2-Flash & GLM-5: Final Capability Merging and Recovery

#### Overview

![MiMo-V2-Flash mixed-source teacher pool](images/d9cb0563-07b9-45c4-a999-14e91e7ff265_image.png)
MiMo-V2-Flash: Mixed-Source Teacher Pool. MiMo-V2-Flash starts from the general SFT checkpoint and assembles teachers from across the post-training pipeline: domain-specific SFT models, RL-trained specialists, and the student model itself ("Self").

> **Note:** 
Self-distillation: Concretely, "Self" is a snapshot of the student at the start of MOPD — a fixed, stable reference distribution. On tokens where the SFT/RL teachers push the student into unfamiliar territory, distilling toward Self prevents catastrophic drift.

> **Note:** 
Teacher routing: Each prompt carries a domain label that deterministically selects a single teacher; per-token advantages are computed against that one teacher. Multi-teacher aggregation is therefore implicit: it happens through sample-level domain mixing, not through per-token ensembling. The "multi-teacher" framing reflects the pool of teachers the student trains against, not a per-token weighted combination.
Used as a final-stage step, MOPD here is doing two jobs at once: capability merging across heterogeneous teacher types, and stabilization against the over-specialization introduced by domain-specific SFT and RL. To further decouple the student from any individual teacher's imperfections, MiMo-V2-Flash additionally interpolates an outcome-reward advantage on top of the OPD signal, which we will discuss in the next subsection.
GLM-5: Stage-Terminal Teachers. GLM-5 starts from the final post-RL checkpoint produced by a sequential Reasoning → Agentic → General RL pipeline. It uses each preceding stage's terminal checkpoint as a teacher. Prompts are drawn from each teacher's own RL training set, so teacher routing is implicit: each prompt pairs with the stage that originally trained on it. Unlike MiMo's mixed-type teacher pool, GLM-5's teachers share lineage and differ only in when they were taken from the pipeline. The role MOPD plays here is therefore slightly different: it’s mainly for capability recovery rather than capability merging across domain teachers. The advantage term stays pure reverse-KL OPD.

![GLM-5 stage-terminal teachers](images/9ef272c4-392e-4729-ad80-54f229fe1e7a_image.png)
In summary, both models position OPD as the final post-training stage, but they differ in two concrete ways. First, teacher composition: MiMo-V2-Flash routes each prompt deterministically to one of several teacher types (SFT, RL specialist, or Self) keyed off the prompt's domain; GLM-5 uses the terminal checkpoint of each prior post-training stage as a teacher, with prompts drawn from that stage's RL training set. Second, what augments the OPD loss: MiMo adds a scaled outcome-reward advantage on top of reverse KL (which will be introduced in the next subsection) while GLM-5 uses pure reverse-KL OPD.

#### Going beyond teachers
Interpolation with outcome reward. A limitation of pure OPD is that the student is optimized to match the teacher's token-level distribution rather than directly optimize task success. When the teacher is strong, dense token-level supervision is a feature; but pure imitation also propagates the teacher's mistakes, style biases, and suboptimal reasoning patterns.
MiMo-V2-Flash addresses this by combining dense OPD advantage with an advantage from an outcome reward model (ORM) . The final advantage is given by:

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
Here, $\alpha$ scales the outcome-reward advantage against the OPD log-ratio. The paper does not report its value or sensitivity, so the trade-off between dense imitation and outcome supervision is left implicit. 

> **Note:** 
What's $\hat{A}^\text{ORM}$?
The paper writes the outcome-reward term generically as $\hat{A}^\text{ORM}$ "advantages computed by the ORMs, including GRPO". GRPO is one natural instantiation but adds complexity: it requires $G > 1$ rollouts per prompt to compute the group baseline, which raises an open question — are those same rollouts also used for the OPD log-ratio, or is OPD computed on a separate $G = 1$ rollout? Other ORM instantiations (e.g., a learned scalar reward minus a value baseline in PPO) preserve G = 1 throughout. The paper does not specify which it uses.
Nevertheless, the following Figure on MOPD-vs-MOPD-w/o-ORM ablation does show that the ORM term contributes non-trivially:

![MOPD vs MOPD without ORM ablation](images/65d8b3fd-7b2e-4b0f-a555-21d28c161063_c29cdfca-991f-4dc4-ba45-de2e055b0589.png)
A useful way to view MiMo’s design is that it keeps OPD as the main dense supervision, but uses outcome reward as an external, corrective signal. This decouples the student from any single teacher's ceiling. Empirically, the combined advantage lets the student exceed teacher accuracy on several benchmarks.
Connection with reward extrapolation. The "going beyond teacher imitation" problem has been studied independently in ExOPD, which takes a related but distinct approach. ExOPD introduces an additional reference model, which is, in practice, a pre-RL student/teacher checkpoint. It measures the teacher-reference delta, and extrapolates beyond the teacher in the direction where the teacher differs from the reference.
From the perspective of learning objectives, MiMo-V2-Flash combines teacher imitation and outcome reward, while ExOPD combines the imitation with the teacher-reference delta. The signals differ, but the structural recipe is identical: keep OPD as the dense imitation core, then add a scaled corrective term. The choice of corrective signal reflects what you trust more (verifiable rewards vs. trajectory of teacher improvement).

#### Who is the best teacher?

![best teacher statistics](images/6bc43e48-0dd4-4642-a72f-d91aa5adc7b6_02db4e21-5bcf-474c-bd43-23aad2b7c918.png)
Across the 12 benchmarking tasks, RL, Self and SFT are the best teacher on 6, 5, and 1 tasks, respectively. This reveals some interesting patterns.
Firstly, RL teachers dominate verifiable-reward benchmarks (math, code, reasoning), while Self wins where the SFT/RL teachers are more likely to distort calibration on broad / open-ended tasks.
Also, MOPD's student exceeds the best teacher on 8 of 12 tasks (largest gain: +4.1 on Arena-Hard Hard Prompt) and underperforms on 4 (largest loss: −6.3 on BrowseComp, where SFT was the best teacher).

> **Note:** 
One note here is the paper did not say that the best-performing teacher per benchmark was used in the final MOPD. That is a plausible interpretation, but not confirmed.

This is important as the best standalone teacher ≠ best distillation teacher. Higher benchmark score can come with worse calibration, worse log-prob support on student rollouts, worse token-level guidance, or a distribution/style mismatch. OPD cares about the teacher’s conditional distribution over the student’s on-policy samples, not just the teacher’s final task accuracy. We refer readers to a recent analysis for details.

### Nemotron-Cascade 2: Intermediate Training Stabilization
One critical observation from Nemotron-Cascade 2 is capability drift as the number of training environments increases. This includes:
  - Non-math RLVR → Math Reasoning: certain RLVR training often reduces model entropy and shortens reasoning traces, thus can negatively impact mathematical reasoning performance, and
  - RLHF → IF: RLHF-oriented optimization can partially trade off against instruction-following behavior.
Where MiMo-V2-Flash and GLM-5 place MOPD at the end of the pipeline as a consolidation step, Nemotron-Cascade 2 inserts it mid-pipeline as a stabilization step. The role shifts: instead of merging or recovering at the very end, MOPD is a periodic re-anchor between specialization stages.

![Nemotron-Cascade 2 cascade RL pipeline with MOPD](images/e6c276b5-c259-403d-aee3-ddc44e128bb2_c11e3ef3-9491-4e55-b877-aad5aace605d.png)
In Nemotron's cascade RL pipeline, each downstream stage is liable to regress capabilities established earlier — math reasoning lost during instruction-following RL, instruction following lost during RLHF. Inserting MOPD as a mid-pipeline reset re-anchors the student to the strongest checkpoint of each capability before further specialization, so subsequent stages train on top of a balanced policy.

#### Multi-Domain RL before MOPD
As part of the foundation for MOPD, Nemotron-Cascade 2 performs Multi-domain RL that covers three capabilities: multiple-choice QA in the STEM domain (55%), agentic tool calling (30%), and structured output for instruction following (15%). 
The authors chose to group these domains into a single multi-domain RL stage for two main reasons:
  - First, no performance degradation across evaluation benchmarks is observed when training on the blended domains. Instead, the model exhibits consistent improvements on benchmarks including MMLU-Pro, 𝜏-Bench, and IF-Bench. 
  - Second, the response lengths and verification times of these datasets are similar, which minimizes training inefficiencies caused by waiting for longer generations or slower environment verification.

#### MOPD implementation
In the main experiments, Nemotron-Cascade 2 uses three teachers, one per capability: a math teacher (the SFT init), an RLHF teacher (helpfulness/safety alignment from the RLHF stage), and a multi-domain teacher (the IF-RL + Multi-domain RL checkpoint).

> **Note:** 
Note: Nemotron's math teacher is the SFT initialization itself, not a math-specialized RL checkpoint. The team relies on the curated SFT data alone for math signal. This is a deliberate choice when SFT data quality is high enough that further math RL would risk shortening reasoning traces (the regression mode the paper itself flags).
Overall, teacher checkpoints are selected directly from the Cascade RL pipeline by choosing the strongest validation checkpoint for each benchmark category, which makes it easy to assemble a capability-diverse teacher pool without introducing external model families. 
Prompts are sampled from the RL training data pools (RLHF, IF-RL, and Multi-domain), as well as from AceReason-Math for math. Similar to MiMo-V2-Flash, Nemotron-Cascade 2 applies IcePop-style truncated importance weighting to account for train-inference mismatch.

#### Benefits in training efficiency
MOPD is substantially more sample- and step-efficient in practice. Starting from the same initial checkpoint, MOPD reaches teacher-level performance substantially faster than GRPO on AIME25 (left figure) and outperforms RLHF with far fewer steps on ArenaHard v2 (right table). 

![AIME25 MOPD vs GRPO efficiency](images/467f6b02-f249-48b5-b8d0-f63cff3f2ccb_image.png)

![ArenaHard v2 MOPD vs RLHF steps](images/ac1056c2-9b53-4b45-9462-53ae33d7ae15_image.png)

### DeepSeek-V4: Scaling MOPD with Better Infra
DeepSeek-V4 trains domain experts independently, using domain-specific SFT + RL (GRPO). This is slightly different from the other three reports where domain teachers are composed of a mixture of {SFT, RL, Self} models, and which can all be traced back to the initial checkpoint from general SFT.
The teacher composition is mostly an empirical choice. What distinguishes DeepSeek-V4's OPD is its scale along two axes that together demand purpose-built infra:
  1. Full-vocabulary logit distillation: Prior OPD-style implementations often estimate KL only on the sampled token. That is cheaper, but it gives high-variance gradients and can cause instability. So they preserve the full logit distribution when computing reverse KL.
  1. Number of teachers in MOPD: More than ten teacher models are used to distill one student. The 10+ teachers span at least four domains (math, coding, agent, instruction following), with some domains further split across three reasoning-effort modes (Non-think, Think High, Think Max), each trained as a separate specialist with its own RL configuration.
These scaling factors, together with the model size (1.6T parameters, 49B activated in DeepSeek-V4-Pro) and context size (1M tokens), pose a set of new challenges to the infra stack. We will introduce them next.

#### Efficient teacher scheduling
Challenge There are two major memory challenges when adopting full-vocab multi-teacher OPD. First, there are many teachers. DeepSeek says the framework supports an effectively unbounded number of teachers, each potentially very large.
Second, full logits are huge. For vocabulary size above 100K, logits are: num_tokens × vocab_size. For long sequences, naively storing full teacher logits for every token and every teacher explodes quickly.
To address these two challenges, DeepSeek made a series of improvements in their infra.

![DeepSeek-V4 teacher scheduling infra](images/e1e516fe-d1cd-4490-98d3-b1ba98758ae2_image.png)
Aside: FP4 for inference-only forwards. Although not OPD-specific, DeepSeek-V4's FP4 (MXFP4) quantization is worth flagging here: it applies to all inference-only forward passes, including teacher and reference. Training steps stay in FP8 via a lossless FP4→FP8 dequantization, leaving the backward pipeline unchanged. The savings here are critical in OPD as each batch may fire 10+ teacher forwards.

#### Correct and efficient resumption: Preemptible and fault-tolerant rollout service
DeepSeek uses a preemptive scheduler: any running task may be preempted. Hardware failures are also common at large scale. 
For normal supervised training, a failed mini-batch can often be retried. For OPD/RL rollout, it is more delicate. The model is sampling stochastic trajectories. If recovery uses fresh randomness, you’re sampling a new trajectory, and the on-policy training distribution drifts.
For instance, if a long generation is interrupted and you restart from scratch with fresh randomness, you are not continuing the same sample. You are drawing a new one. That creates length bias:
  - Short completions are more likely to finish before interruption.
  - Long completions are more likely to be interrupted.
  - If interrupted completions are freshly resampled, long samples are replaced more often.
This skews the accepted-sample distribution toward shorter outputs. Due to this length bias, regenerating unfinished requests from scratch is mathematically incorrect. 
Approach DeepSeek implements a token-granular Write-Ahead Log (WAL): Whenever a new token is generated, it is immediately appended to the request’s WAL. During preemption, the inference engine pauses and saves the KV cache of unfinished requests. On resumption, the system continues decoding from the persisted WAL and saved KV cache. If there is a fatal hardware error, it can rerun prefill on the persisted WAL tokens to reconstruct the KV cache.
Suppose the model starts generating: A B C D E F. Due to cluster failure, the task gets preempted after: A B C. WAL helps persist A B C in a log, and restore or reconstruct its KV cache. The generation can resume from C. This preserves the identity of the original sample.

> **Note:** 
    - Deterministic regeneration with the same seed could fix correctness if the inference stack is batch-invariant and deterministic. But that still requires rerunning decoding from the beginning, so it is less efficient than WAL.
    - In a previous post, we discussed preemption and resumption in async RL. It’s important to note that preemption with WAL is not particularly designed for async RL and training speed. It is about ensuring correctness under failure.
Extension to Agentic OPD/RL For agentic tasks, the rollout includes environment transitions in addition to model-generated tokens. If environment transitions are not reproducible, the OPD data is corrupted: the student may be trained on trajectories that would not have happened under the original environment state. 
DeepSeek handles fault tolerance in agentic tasks within a separate DeepSeek Elastic Compute (DSec). Specifically, DSec keeps a globally ordered trajectory log for each sandbox. It records every command invocation and result. On resumption, it can fast-forward by replaying cached results instead of rerunning commands. This avoids errors from re-executing non-idempotent operations and enables deterministic replay. This is the sandbox analogue of token WAL.

#### Efficient global planning: decoupling metadata from per-token payload
OPD needs both global planning and per-token training data. Global planning asks:
  1. How should we shuffle examples?
  1. How should we pack variable-length sequences?
  1. Which samples use which teacher?
These tasks don’t need the heavy per-token payload (e.g., token ids, attention masks, teacher hidden states, etc) which becomes huge particularly in full-vocab OPD over a million-token context. If you load all heavy fields for all samples just to shuffle or pack data, memory pressure becomes enormous.
To avoid this, DeepSeek-V4 separates metadata loading (lightweight, for global planning) from per-token payload (heavy, for actual training), as shown below:
| Usage | What it includes | Category | Lightweight / heavy |
| Planning |   • sample id
  • length
  • teacher id
  • domain 
  • offsets
  • packing metadata | Metadata | lightweight |
| Training |   • tokens
  • attention masks
  • loss masks
  • logprobs
  • teacher hidden states
  • possibly rewards or advantages | Per-token payload | heavy |
Specifically, metadata is loaded for the whole rollout dataset to do global shuffling and packing layout computation. Heavy per-token fields are loaded through a shared-memory data loader, avoiding duplicate intra-node copies. These heavy fields are released immediately after mini-batch consumption.

### Kimi K3: Distilling across Domains and Reasoning Efforts
[Kimi K3](https://arxiv.org/pdf/2607.24653) follows a clean three-stage post-training pipeline: SFT establishes the baseline agent policy, RL produces specialized experts, and MOPD consolidates those experts into a unified model.
What makes Kimi K3 distinctive is that its teacher pool varies along two axes. The team trains experts for three broad domains:
  - General tasks: general experience, vision, reasoning, faithfulness, search, and knowledge work
  - General agents: long-horizon assistant tasks, deep research, and paragraph-level writing
  - Coding agents: software engineering, coding experience, kernel tasks, and web development
Each domain is trained at three reasoning-effort levels: low, high, and max, producing nine teachers in total. During MOPD, the training procedure samples a domain and an effort level, then routes the example to the corresponding teacher. 
Kimi K3 uses the familiar sampled-token OPD signal: the stop-gradient log-probability ratio between the selected teacher and the student. It additionally clips this reward to a fixed range, preventing unusually large teacher–student disagreements from producing extreme updates. This is a different stabilization mechanism from the IcePop-style train/inference-ratio masking used by MiMo-V2-Flash, GLM-5, and Nemotron-Cascade 2.
Two implementation choices are particularly interesting. First, the team experimented with a more fine-grained top-k distillation objective, but found no clear improvement in either convergence speed or final performance. In their setting, the cheaper sampled-token signal was sufficient. Second, the dense OPD reward integrates directly with Kimi’s existing RL framework, including partial-rollout training for long-horizon agentic tasks.
Conceptually, Kimi K3 extends the capability-merging interpretation of MOPD. Its teachers do not merely specialize by domain: they also encode different test-time compute policies. MOPD therefore consolidates both the capability and its reasoning budget.

### Summary
Convergence. The five frontier reports span very different models: 309B–2.8T parameters, 32k–1M context, agent-first to math-first emphasis. Yet, they land on a remarkably consistent OPD core. All adopt reverse KL over student rollouts as the central loss, employ a multi-teacher framework, and three of five explicitly adopt IcePop-style train/inference mismatch mitigation.
The convergence is notable because the underlying motivations differed: capability merging across heterogeneous specialists (MiMo-V2-Flash, DeepSeek-V4, Kimi K3) versus forgetting recovery across sequential RL stages (GLM-5, Nemotron-Cascade 2). Reverse-KL OPD turned out to be the right primitive for both.
Divergence. A few interesting differences sit downstream of the algorithm:
  - Teacher composition. MiMo-V2-Flash mixes teacher types (SFT, RL specialist, Self); GLM-5 chains stages (each prior post-training stage's terminal checkpoint); Nemotron-Cascade 2 mixes capabilities (math-as-SFT-init, RLHF teacher, multi-domain RL teacher); DeepSeek-V4 scales count (10+ RL specialists, no SFT-only, no Self); and Kimi K3 organizes nine RL experts as a three-domain × three-effort grid.
  - Position in the pipeline. MiMo-V2-Flash, GLM-5, DeepSeek-V4 and Kimi K3 run MOPD at the end as a final consolidation. Nemotron-Cascade 2 runs it mid-pipeline as a stabilization point between specialization stages. The choice reflects whether you do forgetting recovery once at the end or continuously reset drift.
  - What augments the OPD signal. MiMo-V2-Flash adds a scaled ORM advantage. Kimi K3 clips the sampled-token log-ratio and reports no clear benefit from a top-k objective. GLM-5 and Nemotron-Cascade 2 retain a sampled-token OPD signal with IcePop-style mismatch mitigation, while DeepSeek-V4 uses full-vocabulary reverse KL.
  - Engineering scale. Only DeepSeek-V4 pushed scale into a regime requiring purpose-built infra: full-vocabulary teacher logits, 10+ teachers, 1.6T parameters, 1M-token context. The other four treat OPD as a comparatively lightweight overlay on existing RL infrastructure.
To close, we’d like to highlight a few directions for future research:
  - Scaling teacher count and teacher size. DeepSeek-V4 shows 10+ trillion-parameter teachers are feasible with the right infra. Whether the marginal benefit of each additional teacher continues to scale or saturates is unknown.
  - Black-box distillation. All four reports rely on teacher logit access. Distilling from API-only teachers, where only sampled tokens are visible, opens a different design space.
  - Teacher-student co-evolution. Distilled students re-enter specialist training to produce stronger teachers in an outer loop. The compute cost is substantial; whether the gains compound or diminish across generations is the empirical question worth answering.
