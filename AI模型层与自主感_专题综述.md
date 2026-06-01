# AI 模型层与机器人「自主感」——专题综述

### —— 大模型如何制造"自主"，以及"被感知自主"为何常常大于"真实自主"

> **定位**：本文是主综述《机器人自主感研究综述》第 4 章（感知算法/AI 模型）的**深度独立扩展**，聚焦两个问题：(1) **VLA、世界模型、机器心智理论等 AI 能力如何让机器人显得"自主、主动、会思考、能随机应变"**，从而抬升**被感知的自主感(perceived agency/autonomy)**；(2) 这些"自主"在多大程度上**真实、可复现**——即剖析"**被感知自主 ≫ 真实自主**"这一落差的技术成因。
>
> **与主综述的分工**：主综述第 4 章给出概览，本文给出谱系、架构、基准数字与批判性证据的全展开。
>
> **证据标注（本文尤为关键）**：AI 模型领域充斥厂商演示与营销叙事，本文严格区分三类证据——**[经验证]**（同行评议/开源可复现/第三方基准）、**[自评]**（作者自报数字、对标公开基准但未经独立复现）、**[厂商演示]**（demo/直播/博客，无论文、无第三方验证）。引用编号 [n] 为本文独立编号，文末附参考文献。**所有"自主感"的归因均属本综述的分析性解读**——原论文报告的是泛化率/成功率等客观指标，"自主感"是这些指标在人机交互中的心理投射。

---

## 导读：六个一句话结论

1. **AI 模型是"自主感"的大脑侧来源**：2023–2026 年，VLA 把机器人从"按脚本执行的自动化设备"重塑为"看起来会理解、会规划、会随机应变的能动体"[1]–[14]。
2. **四条技术线叠加制造自主感**：①语言+世界知识注入（"懂我在说什么"）②跨本体与开放世界泛化（"换个身体/进个陌生家也能干")③快慢双系统+流畅动作生成（"动得像活物"）④"先想后做"的显式自然语言推理（"它在思考、在规划"）。
3. **"先想后做"是最强信号**：世界模型（V-JEPA 2、DreamerV3）让机器人在动手前"脑内推演后果"，VLA 用自然语言外化推理（Gemini Robotics 1.5 的 Embodied Thinking）——把不可见的决策变成可读的"意图"[11][17][18]。
4. **机器心智理论既"涌现"又"幻觉"**：LLM 在标准 ToM 测验上可匹配甚至超越人类[29][34]，但对**逻辑无关的扰动崩溃**、被系统综述判为"理解幻觉"[30][31][33]——"懂我"很大程度是被提示触发、对题面表层敏感的表象。
5. **主动性有最硬的实验支撑**：主动（事前预判并解释）相比被动显著提升被感知智能与信任[42]——这是"自主感"少数被严格实验验证的部分。
6. **但"被感知自主 ≫ 真实自主"**：当前机器人的"自主"在很大程度上是**条件化、借来的、被精心呈现的**——依赖隐藏的人类（遥操作/预设技能）、受控的分布、流畅的语言表象与剪辑过的时间窗；移除任一条件，落差即暴露[44]–[57]。

---

## 1. 框架：自主感的"AI 大脑"侧

主综述区分了两条线索——①被感知的能动性（观察者侧心理建构）与②真实技术自主性（系统侧工程属性）。本文聚焦**支撑这两条线索的 AI 能力栈**，并贯穿一个批判性论点：

> **AI 模型同时在做两件事**——一方面真实地提升了机器人的泛化与操作能力（②的进步），另一方面以远超②的速度抬升了①（被感知自主感）。二者的落差，正是本文要剖析的核心。

被感知自主感的"AI 来源"可归为**四条彼此叠加的技术线**（第 2–4 节展开），而其"落差"可归为**六大技术成因**（第 5 节）。

---

## 2. VLA 与具身基础模型：把"通用大脑"装进机器人

### 2.1 谱系：从单任务到具身基础模型

视觉-语言-动作模型(VLA)的三年演进，是"自主感"技术叙事的主轴：

- **奠基（RT 系列）**：RT-1（2022）用 Transformer 把"图像+语言指令"映射为离散动作 token，700+ 任务、已见任务 97%、未见指令泛化 76%[1]；**RT-2（2023）** 把动作当作"文本 token"对视觉-语言模型做协同微调，首次让机器人表现出**调用世界常识做基础推理**（认符号、链式指令、组合推理 ~82%）——这是"它好像懂我在说什么"的直接技术来源[2]；**Open X-Embodiment/RT-X（2023）** 用 100 万+ 真实轨迹、22 种本体证明**跨本体正迁移**（RT-1-X 比单体专用最高 +50%）[3]。
- **开源可复现线（把"宣称"拉回"可证伪"）**：**Octo**（2024，首个完全开源通用策略）[4]；**OpenVLA**（2024，7B 开源，跨 29 任务比闭源 RT-2-X(55B) 绝对 +16.5%、参数少 7×）[5]；**OpenVLA-OFT**（2025，优化微调把 LIBERO 从 76.5%→97.1%、动作快 26×）——其关键论点发人深省：**"看起来更聪明"往往来自工程化的动作解码而非更强的"智能"**[6]；清华 **RDT-1B**（2024，1.2B 扩散基础模型）[14]。
- **产业旗舰（流匹配/双系统）**：Physical Intelligence **π0/π0.5**（流匹配动作专家，π0.5 宣称在**完全陌生家庭**清厨房/卧室，OOD ~94%）[7][8]；**NVIDIA GR00T N1**（开放人形基础模型，双系统+扩散 Transformer）[9]；**Figure Helix**（System 1/2，7–9Hz 语义 + 200Hz 控制、35 自由度）[10]；**Google DeepMind Gemini Robotics 1.5**（ER 编排器 + VLA 执行器，含 Motion Transfer 零样本跨本体迁移与 Embodied Thinking）[11]。
- **中国生态**：智元 **GO-1**（分层 ViLLA，AgiBot World 100 万+ 轨迹，长程 >60%、较 RDT +32pt）[12]；宇树 **UnifoLM-VLA-0**（G1 上单一策略完成 12 类任务）[13]。

### 2.2 "自主感"的四个技术来源（精确命中归因条件）

为什么这些模型"显得自主"？因为其表观特征精确命中了被感知能动性的归因条件（主综述第 2 章）：

1. **语言+世界知识 → "懂我在说什么、会推理"**（RT-2 起[2]）；
2. **跨本体与开放世界泛化 → "换个身体/进个没见过的家也能干活"**（RT-X[3]、OpenVLA[5]、π0.5[8]）——直击"自主/通用"的大众直觉；
3. **快慢双系统 + 流匹配/扩散动作生成 → 高频、连续、不机械的动作**（Helix[10]、GR00T[9]、π0[7]）——**流畅性本身即强能动信号**；
4. **"先想后做"的显式自然语言推理 → 把不可见决策外化为可读"意图"**（Gemini Robotics 1.5 的 Embodied Thinking[11]、π0.5 的高层离散 token[8]）——最直接诱发"它在思考、在规划"的归因。

### 2.3 基准与"真实数字"速查表

**表 1　代表性模型的真实基准数字与证据性质**

| 模型 | 关键基准/场景 | 真实数字 | 证据性质 |
|---|---|---|---|
| RT-1 [1] | 真实 700+ 任务 | 已见 97%；未见指令 76% | **经验证**（论文） |
| RT-2 [2] | 真实未见物体 | 易 70–84%/难 62–76%；符号理解 ~82% | **经验证** |
| OpenVLA [5] | 29 任务多本体 | 比 RT-2-X(55B) 绝对 +16.5%、参数少 7× | **经验证**（开源） |
| OpenVLA-OFT [6] | LIBERO 四套件 | 76.5%→97.1%；动作快 26×、延迟低 3× | **经验证**（开源） |
| π0.5 [8] | 未见真实家庭 OOD | 抽屉放物/语言跟随 ~94%；~100 环境后逼近"在测试家训练" | **自评**（官方） |
| GO-1 [12] | 复杂长程真机 | >60%，较 RDT +32pt | **经验证**（论文） |
| Gemini-ER 1.5 [11] | 15 个具身推理基准 | 综合分 SOTA（对标学术 benchmark） | **自评**（对标公开基准） |
| Figure Helix [10] | 8 小时自主班次/双机协作 | 无第三方数字；存遥操作质疑 | **厂商演示**（demo-only） |
| UnifoLM-VLA-0 [13] | G1 上 12 类任务 | 单 checkpoint 完成全部、抗扰动 | **厂商发布**（自报） |

> **批判提示**：学界开源线（Octo、OpenVLA/-OFT、RDT、GO-1，配合 **LIBERO**、**SimplerEnv**[15] 等基准）提供了定量、可复现、可证伪的泛化数据；而产业旗舰最震撼的自主表现（Helix 的 8 小时无人班次、各家长程家务长视频）多为**厂商演示**，缺第三方验证，个别还面临遥操作质疑[10]。即便 π0.5、Gemini-ER 1.5 这类有数字的成果，其 94%、"基准 SOTA" 也主要是**作者自评**而非独立复现。

---

## 3. 世界模型、主动感知与规划："先想后做"的能力栈

世界模型让机器人在动手前先在"脑内"推演后果——这是把机器人感知为"会思考、有意图"而非纯反射的认知基础。

### 3.1 世界模型本体（想象/预测的引擎）

- **V-JEPA 2 / V-JEPA 2-AC（Meta，2025）**[17]：>100 万小时视频自监督预训练（8B），在**表征空间**而非像素空间预测；动作版仅用 **<62 小时**无标注机器人视频后训练，即在两个实验室的 Franka 臂上**零样本**用图像目标抓放（Reach 100%、抓取 65–80%）。机制是"先想后做"的教科书式实现——用交叉熵法在动作空间搜索使"想象的未来表征"逼近目标，**MPC** 下只执行第一步再重规划[17]。**[经验证]**（真机抓取实测，但成功率中等）。
- **DreamerV3（DeepMind，2025，Nature）**[18]：用循环状态空间模型学环境动态，行为完全**在想象出的潜在轨迹上**训练；单一固定超参跨 150+ 任务，并**无人类数据**从零在 Minecraft 挖到钻石。"在想象中学习"的最纯粹范式。**[经验证]**（Nature 同行评议+开源；机器人任务为仿真）。
- **生成式世界模型平台**：NVIDIA **Cosmos**（物理 AI 的世界基础模型平台）[19]；DeepMind **Genie 2/3**（从图/文生成可交互、可导航的想象环境，Genie 3 达 720p/24fps、一致性数分钟、可"文字改天气"做"如果…会怎样"）[20][21]；Wayve **GAIA-1/2**（自动驾驶生成式世界模型，按需合成罕见/安全攸关场景）[22]；**1X World Model**（人形机器人"用比特而非原子做评估"——在想象中预演策略成败）[23]；智元相关 **Genie Envisioner**（想—评—做闭环）[24]。**[多为研究预览/平台宣称，演示为主]**。

### 3.2 潜在空间规划与主动感知

- **潜在空间规划/MPC**：**TD-MPC2**（在无解码器隐式世界模型的潜在空间做轨迹优化，单 317M 智能体掌握 80 个跨域任务）[25]——"在抽象表征里向前推演若干步、择优执行"的代表作。
- **主动感知 active perception**：**Vision in Action（ViA，Stanford，2025）** 用 6 自由度机器人"脖子"让相机像人一样主动移动，从人类示范学到"搜索/跟踪/聚焦"策略[26]；**神经抓取性场（NGF，NeurIPS 2024）** 把主动感知形式化为"信息增益驱动的下一最佳视角"[27]。"先转头看清楚再下手"这一行为本身极易被读作"它在思考、在权衡"。
- **可供性/意图**：**RT-Affordance（2024）** 先提"可供性计划"再驱动执行——机器人显式推理"这个把手是用来拉的"，极大增强被感知的意图性[28]。

### 3.3 为什么这些技术让机器人"显得有意图"

**Foresight（预判后果）+ Imagination（脑内推演）+ 主动信息获取** 三者叠加：观察者看到的是"它在动手前停顿、权衡、然后选了更稳妥的一手"——这与人类"三思而后行"的外显特征同构，是自主感的最强来源。

> **局限（务必并列）**：①**视觉合理 ≠ 物理正确**（生成世界模型长程 rollout 出现能量漂移、几何不一致）；②**长程必漂移**（自回归曝光偏差导致复合误差，Genie 3 自陈一致性仅"分钟级"）；③**规划很慢**（V-JEPA 2 实测 Cosmos 基线 4 分钟/动作，即便高效版也 16 秒/步）；④**真机成功率仍中等**（V-JEPA 2-AC 抓盒仅 25%）；⑤**评估无统一标准**[17]。

---

## 4. 机器心智理论、意图建模与主动交互："懂我、预判我、主动关照"

这一组能力让机器人显得"读懂我、预判我、主动关照我、像有自己的意图"——是 anticipatory 主动行为与被感知能动性的**认知引擎**。但其"宣称"与"验证"之间缺口最大。

### 4.1 机器心智理论：涌现派 vs 幻觉派

这是贯穿本节的主轴对立，建议以"**同一能力，在标准测验上漂亮、在扰动/交互/具身场景下打折**"作为统一解释框架。

**"涌现派"证据**：
- Strachan 等（2024, *Nature Human Behaviour*，与 1,907 名人类对照）：GPT-4 在间接请求、错误信念、误导、反讽上**达到甚至超过人类**，唯 faux pas 显著偏低[29]；
- Kosinski（2023）：GPT-4 在 40 个错误信念任务上 ~95%（≈6–7 岁儿童），主张 ToM 或为语言建模的**副产品自发涌现**[32]；
- Street 等（2024）：GPT-4 在**6 阶心智推断**上超过成人[34]。

**"幻觉派"证据**：
- Verma, Bhambri & Kambhampati（HRI 2024，"An Illusion?"）：标准测验"极漂亮"，但加入**不一致信念/无信息上下文/信念坚定度**等扰动即**崩溃**——"扰动打破了这个幻觉"[30]；
- Ullman（2023）：对错误信念故事做**逻辑无关的小改动**，模型在原本答对的题上突然答错[31]；
- Marchetti 等（2025，系统综述）：判定 LLM **不具备真正的 ToM**，是"功能性表现而无底层认知机制"的**理解幻觉**；成因是能力-表现缺口 + 测验偏向 LLM 强项且**局限于纯文本**[33]；
- SOTOPIA（ICLR 2024）：在**交互式**社会智能评测中，困难场景下 GPT-4 目标达成率**显著低于人类**[38]。

> **对自主感的含义**："懂我"很大程度是**被提示触发、文本受限、对题面表层敏感**的表现——被感知的自主感因此可能是脆弱的假象（呼应第 5 节）。

### 4.2 把 LLM 与贝叶斯逆向规划结合：让"读心"更鲁棒

两条提升鲁棒性的主线殊途同归——把 LLM 的灵活性与**贝叶斯逆向规划的稳健性**结合，正面回应"脆弱性"批评：
- **LAIP（2025）**：用 LLM 生成假设与似然，交贝叶斯逆向规划算后验；在所测任务上接近最优、优于纯 LLM 与思维链，**即使用小模型也能改进**[35]。
- **AutoToM（NeurIPS 2025 Spotlight）**：自动化贝叶斯心智推断，横跨 5 个基准超越现有方法，且**在长上下文下波动性显著低于大型推理模型**[36]——直接回应脆弱性批评，说明"自主感的表层性"可工程改善。
- **RecToM（2025）**：首个会话推荐场景的机器 ToM 基准，发现 SOTA LLM 难以"在动态对话中追踪不断演化的意图并对齐策略"[37]。

### 4.3 意图建模与主动式人机交互

- **意图推断综述（Hoffman 等, *Annual Review* 2024）**：贝叶斯/神经两路成熟，但**短程、领域受限、目标集多封闭**[39]——意味着"会预判"的自主感目前适用范围窄。
- **主动式 HRI 的定义与路径**：综述（2024, ACM THRI）给出规范定义——**自发(self-initiated) + 预期(anticipatory) + 改变导向(change-oriented)**[40]；两条实现路径——**推理意图**（你要出门就替你开门）vs **推理未来**（预报有雨就建议带伞）[41]。
- **主动性的硬实验证据**：LeMasurier 等（HRI 2024，N=186）：**主动**（事前预判并解释）相比被动相比无解释，在**被感知智能**（4.55>4.12>3.57）、**可信度**、**时机恰当性**上均显著更高，186 人中 127 偏好主动[42]。**这是"自主感"少数被严格被试内实验验证的部分。**

### 4.4 LLM 驱动的社会系统：用记忆+情绪制造"个体感"

**Nadine（2024）** 以 GPT-4 + ReAct 为核心，结合**类人情节记忆**与 **ALMA 情绪模型**（映射到 PAD 空间）——记忆（"它记得我"）+ 情绪（"它有心情、会被我影响"）+ 自我解释，是制造"它是有内在状态的个体、像有自己意图"的最直接体验工程[43]。**[系统已实现；交互优越性的对照证据有限]**。

---

## 5. 局限与瓶颈："被感知自主 ≫ 真实自主"的六大技术成因

这是本专题的批判性核心。把证据归纳，"自主感大于真实自主"的落差可拆为**六个相互叠加的技术成因**。

### 5.1 回路里的人类被隐藏（Wizard-of-Oz / agenticness 脚手架）
大量"惊艳"演示实为人类遥操作。最有力的实证是 **2025 年 12 月特斯拉 Optimus** 在"Autonomy Visualized"活动中后仰摔倒时，做出"摘 VR 头显"的抓取动作——精确复刻遥操作员动作[56]；2024 年 10 月"We, Robot"的机器人也被证实"heavily teleoperated"却未明确披露。更系统地，Raptis 等（2025）的 agenticness 综述揭示：所谓自主系统普遍依赖**预设低层技能库、few-shot 提示、人在回路**——"自主感"背后是被隐藏的人类设计，本质是"**分布式/借来的自主**"[55]。

### 5.2 语言流畅性 ≠ 物理能力（perception-to-action gap）
Fang 等（NYU, 2025）系统证明：VLA 的视觉-语言主干能给出"连贯的高层意图/规划"，但**不能可靠转化为精确的运动执行**；遇分布外视觉观测时"策略正确、动作失败"；且**用动作数据微调会侵蚀原 VLM 的通用推理**[45]。语言层的流畅制造高自主感，动作层在 OOD 下崩溃决定低真实自主。

### 5.3 靠伪相关走捷径，而非真正理解（最锋利的证据）
**LIBERO-Plus（2025）** 对 SOTA VLA 做七维度扰动：**相机视角变化使成功率从 ~95% 跌至 <30%**；更惊人的是——把语言指令**清空**，OpenVLA-OFT 成绩"基本不变"，即其表面鲁棒性其实来自"**几乎完全忽略语言输入**"、依赖对狭窄线索的过拟合[46]。一个"看似听懂指令、自主完成任务"的系统，可能在无视语言、靠数据伪相关走捷径。

### 5.4 演示分布 ≠ 部署分布（OOD/sim2real 崩溃）
统一平台基准化（Zhang 等, 2025）显示：ID 下 π0 72.3%、ACT 48.3%，**OOD 下分化更剧**（ACT 从 48.3% 崩到 5.5%，π0 仅降到 58.5%）——"当前模型不是真正的通才，而是专门化于其训练数据所对应的环境"[47]。叠加 **sim2real 鸿沟**（传感/光照/材料差异系统性失效）[49] 与 Scientific American 综合的专家判断（把 2D 视频转成 3D 精细动作"通常非常难"；具身数据严重不足）[50]。

### 5.5 时间与误差维度被压缩（长程误差累积 + 实时延迟）
短演示掩盖了**长程误差累积**（模仿学习中微小偏离沿轨迹"级联失败"）[与7相关]；以及**实时延迟**——NVIDIA **VLA-Perf**（2026）实测 π0 在边缘 GPU Jetson Thor 仅 **19.0 Hz**、大模型(81B)即便顶级 GPU 也只 9.6 Hz，瓶颈是自回归解码"memory-bound"[52]；而流畅交互需 20–30 Hz、安全动态操作需 ≥10–20 Hz。剪辑过的演示视频隐藏了延迟/卡顿。这也解释"云依赖"：要高自主就得上数据中心算力。

### 5.6 数据/遥操作依赖 + 缺稳健对齐与第三方复现
VLA 进步受"大规模真机数据稀缺"制约，数据靠**人类遥操作逐条采集**；业界用"**数据飞轮**"（部署→观察失败→采数→重训）持续喂养[51]——这本质承认"当前自主是被人类数据'租来'的而非内生的"。安全侧，**BadRobot（ICLR 2025）** 证明具身 LLM 可被**物理世界越狱**，存在"语言输出空间与动作空间的安全错位"[53][54]。评测侧，演示驱动 + cherry-picking + 缺独立复现，使"自主"被系统性高估。

### 5.7 小结：一句话结论
**当前机器人的"自主"在很大程度上是一种条件化、借来的、被精心呈现的自主**——它依赖隐藏的人类、受控的分布、流畅的语言表象与剪辑过的时间窗。当这四项条件中的任意一个被移除（无人干预、分布外、长程、未剪辑），自主感与真实自主之间的落差就会暴露。冷静的评估标准应是：**迁移(跨物体/环境/任务)是否被显式证明、在含扰动与重置成本的第三方可复现条件下、于长程实时闭环中、且无隐藏遥操作**——满足这些之前，"自主感"不应被默认为"真实自主"。

---

## 6. 结论与开放问题

**结论**：2023–2026 年，AI 模型层确实带来了机器人泛化与操作能力的**可测量跃升**（开源线已证），并以更快速度抬升了**被感知的自主感**（四条技术线叠加）。但"被感知"与"被验证"之间存在系统性落差（六大成因）。**"自主/主动/随机应变"在很大程度上是"真实能力进步 + 拟人化心理投射 + 营销叙事"三者共同放大的被感知结果**——值得肯定其交互价值，但远未达到"机器真有自己的意图与心智"。

**开放问题**：
1. **如何把"自主感"建立在真实能力之上**：从 prompted/脆弱的 ToM、靠伪相关走捷径的 VLA，走向稳健、可迁移、长程实时的真实自主，路径尚不清晰[30][46][47]。
2. **评测的可复现与生态效度**：需要含扰动、重置成本、第三方、长程闭环的标准化基准，以遏制演示驱动的高估[46][47]。
3. **机器 ToM 的鲁棒化**：LAIP/AutoToM 等"LLM+贝叶斯"混合是否能从根本上解决"扰动崩溃"，仍待更大规模验证[35][36]。
4. **披露与对齐**：遥操作成分的透明披露、物理世界越狱的防护、动作-语言安全对齐，是"负责任自主感"的前提[53][55]。
5. **"机器显得自主"与"人感到掌控"的张力**：机器越主动，用户的能动感未必越高（见主综述第 6 章与人因专题）——AI 能力的提升须与人因校准协同。

---

## 参考文献

**VLA 与具身基础模型**
1. Brohan, A., et al. (2022). RT-1: Robotics Transformer for Real-World Control at Scale. arXiv:2212.06817. https://arxiv.org/abs/2212.06817
2. Brohan, A., et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. arXiv:2307.15818. https://arxiv.org/abs/2307.15818
3. Open X-Embodiment Collaboration (2023). Open X-Embodiment: Robotic Learning Datasets and RT-X Models. arXiv:2310.08864. https://arxiv.org/abs/2310.08864
4. Octo Model Team (Ghosh, Walke, et al.) (2024). Octo: An Open-Source Generalist Robot Policy. arXiv:2405.12213. https://arxiv.org/abs/2405.12213
5. Kim, M. J., Pertsch, K., Karamcheti, S., et al. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. arXiv:2406.09246. https://arxiv.org/abs/2406.09246
6. Kim, M. J., Li, C., Hausman, K., et al. (2025). Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT). arXiv:2502.19645. https://arxiv.org/abs/2502.19645
7. Black, K., Brown, N., Driess, D., et al. (Physical Intelligence) (2024). π0: A Vision-Language-Action Flow Model for General Robot Control. arXiv:2410.24164. https://arxiv.org/abs/2410.24164
8. Physical Intelligence (2025). π0.5: a Vision-Language-Action Model with Open-World Generalization. arXiv:2504.16054. https://arxiv.org/abs/2504.16054
9. NVIDIA (Fan, Zhu, et al.) (2025). GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. arXiv:2503.14734. https://arxiv.org/abs/2503.14734
10. Figure AI (2025). Helix: A Vision-Language-Action Model for Generalist Humanoid Control. https://www.figure.ai/news/helix
11. Gemini Robotics Team (Google DeepMind) (2025). Gemini Robotics 1.5. arXiv:2510.03342. https://arxiv.org/abs/2510.03342
12. AgiBot-World Team (OpenDriveLab & 智元) (2025). AgiBot World Colosseo / GO-1. arXiv:2503.06669. https://arxiv.org/abs/2503.06669
13. Unitree (2025). UnifoLM-VLA-0. https://unigen-x.github.io/unifolm-vla.github.io/ （未检索到 arXiv 编号）
14. Liu, S., Chen, et al. (Tsinghua) (2024). RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation. arXiv:2410.07864. https://arxiv.org/abs/2410.07864
15. Li, X., et al. (2024). Evaluating Real-World Robot Manipulation Policies in Simulation (SimplerEnv). arXiv:2405.05941. https://arxiv.org/abs/2405.05941
16. (2025). Vision-Language-Action Models in Robotic Manipulation: A Systematic Review. arXiv:2507.10672. https://arxiv.org/abs/2507.10672

**世界模型、规划与主动感知**
17. Assran, M., Bardes, A., Fan, D., et al. (Meta) (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. arXiv:2506.09985. https://arxiv.org/abs/2506.09985
18. Hafner, D., et al. (2025). Mastering Diverse Control Tasks through World Models (DreamerV3). *Nature* 640:647–653. https://doi.org/10.1038/s41586-025-08744-2
19. NVIDIA (2025). Cosmos World Foundation Model Platform for Physical AI. arXiv:2501.03575. https://arxiv.org/abs/2501.03575
20. DeepMind (2024). Genie 2: A large-scale foundation world model. https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/
21. DeepMind (2025). Genie 3: A new frontier for world models. https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/
22. Wayve (2023/2025). GAIA-1 (arXiv:2309.17080) / GAIA-2 (arXiv:2503.20523). https://arxiv.org/abs/2503.20523
23. 1X Technologies (2024/2025). 1X World Model. https://www.1x.tech/discover/1x-world-model
24. (2025). Genie Envisioner: A Unified World Foundation Platform for Robotic Manipulation. arXiv:2508.05635. https://arxiv.org/abs/2508.05635
25. Hansen, N., Su, H., & Wang, X. (2024). TD-MPC2: Scalable, Robust World Models for Continuous Control. arXiv:2310.16828 (ICLR 2024). https://arxiv.org/abs/2310.16828
26. Xiong, H., Xu, Z., et al. (Stanford) (2025). Vision in Action: Learning Active Perception from Human Demonstrations. arXiv:2506.15666. https://arxiv.org/abs/2506.15666
27. Ma, H., et al. (2024). Active Perception for Grasp Detection via Neural Graspness Field. *NeurIPS 2024*.
28. (Google DeepMind) (2024). RT-Affordance: Affordances as an Intermediate Representation for Actions. arXiv:2411.02704. https://arxiv.org/abs/2411.02704

**机器心智理论、意图与主动交互**
29. Strachan, J. W. A., et al. (2024). Testing theory of mind in large language models and humans. *Nature Human Behaviour* 8(7):1285–1295. https://doi.org/10.1038/s41562-024-01882-z
30. Verma, M., Bhambri, S., & Kambhampati, S. (2024). Theory of Mind abilities of LLMs in Human-Robot Interaction: An Illusion? arXiv:2401.05302 (HRI 2024). https://arxiv.org/abs/2401.05302
31. Ullman, T. (2023). Large Language Models Fail on Trivial Alterations to Theory-of-Mind Tasks. arXiv:2302.08399. https://arxiv.org/abs/2302.08399
32. Kosinski, M. (2023). Theory of Mind May Have Spontaneously Emerged in Large Language Models. Stanford GSB WP 4086 / arXiv:2302.02083. https://arxiv.org/abs/2302.02083
33. Marchetti, A., et al. (2025). Artificial Intelligence and the Illusion of Understanding: A Systematic Review of ToM and LLMs. *Cyberpsychology, Behavior, and Social Networking* 28(7):505–514. https://doi.org/10.1089/cyber.2024.0536
34. Street, W., et al. (2024). LLMs achieve adult human performance on higher-order theory of mind tasks. arXiv:2405.18870. https://arxiv.org/abs/2405.18870
35. Gelpí, R., Xue, A., & Cunningham, W. A. (2025). Towards Machine Theory of Mind with Large Language Model-Augmented Inverse Planning. arXiv:2507.03682. https://arxiv.org/abs/2507.03682
36. Zhang, Z., Jin, M., Jia, Z., et al. (2025). AutoToM: Scaling Model-based Mental Inference via Automated Agent Modeling. arXiv:2502.15676 (NeurIPS 2025). https://arxiv.org/abs/2502.15676
37. Li, et al. (2025). RecToM: A Benchmark for Evaluating Machine Theory of Mind in LLM-based Conversational Recommender Systems. arXiv:2511.22275. https://arxiv.org/abs/2511.22275
38. Zhou, X., et al. (2024). SOTOPIA: Interactive Evaluation for Social Intelligence in Language Agents. ICLR 2024, arXiv:2310.11667. https://arxiv.org/abs/2310.11667
39. Hoffman, G., Bhattacharjee, T., & Nikolaidis, S. (2024). Inferring Human Intent and Predicting Human Action in Human–Robot Collaboration. *Annual Review of Control, Robotics, and Autonomous Systems*. https://doi.org/10.1146/annurev-control-071223-105834
40. Koch van den Broek, M., & Moeslund, T. B. (2024). What is Proactive Human-Robot Interaction? — A Review. *ACM THRI* 13(4). https://doi.org/10.1145/3650117
41. Buyukgoz, S., Grosinger, J., Chetouani, M., & Saffiotti, A. (2022). Two ways to make your robot proactive. *Frontiers in Robotics and AI* 9:929267. https://doi.org/10.3389/frobt.2022.929267
42. LeMasurier, G., et al. (2024). Reactive or Proactive? How Robots Should Explain Failures. *ACM/IEEE HRI 2024*. https://doi.org/10.1145/3610977.3634963
43. Kang, D., Ben Moussa, M., & Magnenat-Thalmann, N. (2024). Nadine: An LLM-driven Intelligent Social Robot with Affective Capabilities and Human-like Memory. arXiv:2405.20189 / *Computer Animation and Virtual Worlds*, https://doi.org/10.1002/cav.2290

**局限、瓶颈与安全**
44. Glawe, M., Schmeckel, S., Brauner, P., & Ziefle, M. (2024). Human Autonomy and Sense of Agency in HRI: A Systematic Literature Review. arXiv:2509.22271. https://arxiv.org/abs/2509.22271
45. Fang, Z., Zhang, et al. (NYU) (2025). From Intention to Execution: Probing the Generalization Boundaries of Vision-Language-Action Models. arXiv:2506.09930. https://arxiv.org/abs/2506.09930
46. Fei, et al. (2025). LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models. arXiv:2510.13626. https://arxiv.org/abs/2510.13626
47. Zhang, Qi, Zheng (2025). Experiences from Benchmarking Vision-Language-Action Models for Robotic Manipulation. arXiv:2511.11298. https://arxiv.org/abs/2511.11298
48. Ren, A. Z., et al. (2023). Robots That Ask For Help: Uncertainty Alignment for LLM Planners (KnowNo). arXiv:2307.01928. https://arxiv.org/abs/2307.01928
49. (2024/2025). The Reality Gap in Robotics: Challenges, Solutions, and Best Practices. *Annual Reviews*. https://doi.org/10.1146/annurev-control-031924-100130
50. Béchard, D. (2025). Why Humanoid Robots and Embodied AI Still Struggle in the Real World. *Scientific American* (2025-12-13). https://www.scientificamerican.com/article/why-humanoid-robots-and-embodied-ai-still-struggle-in-the-real-world/
51. Grannen, J., Pan, et al. (Stanford) (2025). Robot-Powered Data Flywheels (Scanford). arXiv:2511.19647. https://arxiv.org/abs/2511.19647
52. Jiang, Clemons, Sankaralingam, Kozyrakis (NVIDIA) (2026). How Fast Can I Run My VLA? (VLA-Perf). arXiv:2602.18397. https://arxiv.org/abs/2602.18397 （新预印本，编号待复核）
53. Zhang, H., et al. (2025). BadRobot: Jailbreaking Embodied LLM Agents in the Physical World. ICLR 2025. https://openreview.net/forum?id=ei3qCntB66
54. (2026). Vision-Language-Action Safety: Threats, Challenges, Evaluations, and Mechanisms. arXiv:2604.23775. https://arxiv.org/abs/2604.23775 （新预印本，编号待复核）
55. Raptis, G., Kapoutsis, A., & Kosmatopoulos, E. (2025). Agentic LLM-based robotic systems: a review on their agenticness and ethics. *Frontiers in Robotics and AI*. https://doi.org/10.3389/frobt.2025.1605405
56. Electrek (2025). Tesla Optimus robot takes a suspicious tumble in new demo. https://electrek.co/2025/12/07/tesla-optimus-robot-takes-suspicious-tumble-in-new-demo/
57. Wu, et al. (2024). ToMBench: Benchmarking Theory of Mind in Large Language Models. ACL 2024, arXiv:2402.15052. https://arxiv.org/abs/2402.15052

---

*核实说明：本文区分 **[经验证]/[自评]/[厂商演示]** 三类证据。标注"新预印本，编号待复核"者（如 VLA-Perf、VLA Safety 综述等 2026 年 arXiv）主题与结论可信、但精确编号请正式引用前二次核对；UnifoLM-VLA-0、Figure Helix 等厂商成果缺第三方复现，引用时务必保留限定语。所有"自主感"归因为本综述的分析性解读，非原论文直接主张。*
