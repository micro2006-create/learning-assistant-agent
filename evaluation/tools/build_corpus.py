"""语料生成工具：按人工撰写的章节要点扩写成结构化中文学习笔记（半自动语料扩充）。

用法（在 dsh1 根目录，先 `cd dsh1`）：
    .venv\\Scripts\\python.exe -m evaluation.tools.build_corpus [--force] [--only 统计学习方法笔记]

说明：
- 每份语料的章节标题与「必须覆盖的具体要点」由人工撰写（见 OUTLINES），模型只负责按要点
  扩写成通顺、具体的教材段落，因此语料的事实骨架是可核对、可控的；
- 生成的 .txt 会直接落到 dsh1/data/，随后由 tools/check_corpus.py 做质量校验（长度、章节数、
  重复段落、具体性），不达标会打印告警；
- 该脚本只在扩充语料时使用，不属于线上运行时依赖，也不参与评测运行。
"""

from __future__ import annotations

import os
import sys
import time

from model.factory import chat_model
from utils.path_tool import get_abs_path

# 每批生成的章节数（一批约 3500~4500 汉字，便于控制单次输出长度）
BATCH_SIZE = 5

SYSTEM_PROMPT = (
    "你是一位严谨的中文技术教材作者，正在为自学者编写《{topic}》学习笔记。"
    "你写的笔记必须具体、准确、可复习：给出概念定义、关键公式（用纯文本符号书写）、"
    "处理流程、数值经验与常见坑，禁止空话套话。"
)

USER_PROMPT = """请扩写《{topic}》学习笔记的第 {start}~{end} 节，每节必须完整覆盖给出的具体要点。

输出格式（严格遵守）：
1. 每节第一行是节标题，用中文方括号包裹，例如：【第三章 决策树】；标题行后必须换行再写正文。
2. 每节正文 700~1000 个汉字，分 3~6 个自然段；需要列流程/步骤时用“1. 2. 3.”写在段内。
3. 正文里禁止出现 Markdown 记号（#、*、-、`、>），也不要输出任何解释、前言、结语。
4. 必须原样包含要点中出现的概念名、公式、数值、方法名与“常见坑”，可以补充必要的推导、
   小例子或对比，但不得引入要点之外的定理名、论文名或不确定的数字。
5. 各节之间不得重复同一段表述，不要写“本节介绍…”“综上所述…”这类空话。

需要扩写的章节与要点：
{spec}"""


def _fmt_spec(sections: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for index, (title, points) in enumerate(sections, start=1):
        lines.append(f"{index}. 【{title}】")
        lines.append(f"   要点：{points}")
    return "\n".join(lines)


def _generate_batch(topic: str, sections: list[tuple[str, str]], start: int, end: int) -> str:
    prompt = USER_PROMPT.format(topic=topic, start=start, end=end, spec=_fmt_spec(sections))
    message = chat_model.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT.format(topic=topic)},
            {"role": "user", "content": prompt},
        ]
    )
    content = message.content
    if isinstance(content, list):  # 兼容多段内容
        content = "".join(str(part) for part in content)
    return str(content).strip()


def _clean(text: str) -> str:
    """去掉模型偶发输出的 Markdown 记号与前后空白。"""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            lines.append("")
            continue
        if line.startswith("```"):
            continue
        while line.startswith("#"):
            line = line.lstrip("#").strip()
        lines.append(line)
    return "\n".join(lines).strip()


def build_file(filename: str, title: str, sections: list[tuple[str, str]], *, force: bool = False) -> str:
    """生成一份语料文件，返回写入的绝对路径。"""
    target = get_abs_path(os.path.join("data", filename))
    if os.path.exists(target) and not force:
        print(f"[跳过] 已存在：{filename}", flush=True)
        return target

    chunks: list[str] = [title, ""]
    total = len(sections)
    for begin in range(0, total, BATCH_SIZE):
        batch = sections[begin : begin + BATCH_SIZE]
        start, end = begin + 1, begin + len(batch)
        print(f"[生成] {filename} 第 {start}-{end} 节 ...", flush=True)
        started = time.time()
        text = _clean(_generate_batch(title, batch, start, end))
        chars = len(text)
        print(f"       完成，{chars} 字，耗时 {time.time() - started:.1f}s", flush=True)
        chunks.append(text)
        chunks.append("")
    content = "\n".join(chunks).strip() + "\n"
    with open(target, "w", encoding="utf-8", newline="\n") as file:
        file.write(content)
    print(f"[写入] {target}，共 {len(content)} 字符", flush=True)
    return target


# ---------------------------------------------------------------------------
# 四份语料的人工章节要点（事实骨架）
# ---------------------------------------------------------------------------
OUTLINES: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "统计学习方法笔记.txt": (
        "统计学习方法",
        [
            (
                "第一章 统计学习的基本概念",
                "统计学习定义：从数据出发归纳规律并对未知数据预测；三要素：模型、策略、算法；"
                "监督/无监督/强化的区别；输入空间与输出空间、假设空间；独立同分布假设；"
                "分类与回归的区别，举例房价预测与垃圾邮件分类",
            ),
            (
                "第二章 损失函数与风险",
                "0-1 损失 L(y,f(x))=1{y≠f(x)}；平方损失 (y-f(x))^2；对数损失 -log p(y|x)；"
                "经验风险 (1/N)ΣL；结构风险=经验风险+λJ(f)；λ 越大模型越简单、越不容易过拟合",
            ),
            (
                "第三章 过拟合、欠拟合与偏差方差",
                "过拟合/欠拟合定义与现象；偏差方差分解 E[(y-f̂)^2]=bias^2+var+σ^2；"
                "缓解过拟合的五种手段；用学习曲线判断高偏差还是高方差",
            ),
            (
                "第四章 数据集划分与交叉验证",
                "训练/验证/测试集比例 7:1.5:1.5；K 折交叉验证，K 常取 5 或 10；留一法；"
                "分层抽样；时间序列不能随机打乱；数据泄漏的两个典型例子",
            ),
            (
                "第五章 泛化误差界与 VC 维",
                "泛化误差=经验误差+泛化上界；Hoeffding 不等式；VC 维定义“能被假设空间打散的最大样本数”；"
                "二维线性分类器的 VC 维为 3；结构风险最小化如何在经验风险与模型复杂度之间折中",
            ),
            (
                "第六章 感知机",
                "模型 f(x)=sign(w·x+b)；误分类损失 L=-Σ y_i(w·x_i+b)；随机梯度下降更新 w←w+ηy_i x_i；"
                "原始形式与对偶形式；收敛定理要求线性可分；异或问题不可分",
            ),
            (
                "第七章 k 近邻",
                "惰性学习；欧氏/曼哈顿/余弦距离；k 过小过拟合、过大欠拟合；多数投票与距离加权；"
                "kd 树建树与搜索；维度灾难；特征必须归一化；暴力检索复杂度 O(Nd)",
            ),
            (
                "第八章 朴素贝叶斯",
                "贝叶斯公式 P(Y|X)=P(X|Y)P(Y)/P(X)；条件独立假设；极大后验估计；"
                "拉普拉斯平滑 (count+1)/(total+K)；对数概率防止下溢；高斯/多项式/伯努利三种变体",
            ),
            (
                "第九章 决策树",
                "信息熵 H=-Σp log2 p；信息增益与信息增益比；基尼指数 Gini=1-Σp^2；"
                "ID3/C4.5/CART 的划分准则与偏差；预剪枝与后剪枝；可解释性与过拟合",
            ),
            (
                "第十章 逻辑回归",
                "sigmoid σ(z)=1/(1+e^-z)；交叉熵损失；梯度 ∂J/∂w=(p-y)x；L1/L2 正则；"
                "极大似然推导；类别不平衡时用 class_weight 或调整阈值；输出概率的校准",
            ),
            (
                "第十一章 支持向量机",
                "最大间隔思想；几何间隔 γ=y(w·x+b)/||w||；优化目标 min 1/2||w||^2 s.t. y(w·x+b)≥1；"
                "对偶问题与 KKT 条件；支持向量；核函数 RBF；软间隔惩罚系数 C 的作用",
            ),
            (
                "第十二章 集成学习",
                "Bagging 自助采样并行降方差；随机森林的特征子采样；Boosting 串行纠错降偏差；"
                "AdaBoost 权重更新与基学习器权重 α=1/2 ln((1-e)/e)；GBDT 用负梯度拟合残差；Stacking",
            ),
            (
                "第十三章 最大熵模型与 EM 算法",
                "最大熵原理；拉格朗日乘子；EM 的 E 步与 M 步；Q 函数 Q(θ,θ_t)=E[log P(X,Z|θ)|X,θ_t]；"
                "收敛到局部最优；高斯混合模型参数更新；K-means 是 EM 的特例",
            ),
            (
                "第十四章 隐马尔可夫模型",
                "三要素 λ=(π,A,B)；齐次马尔可夫性与观测独立性；前向/后向算法复杂度 O(N^2 T)；"
                "Baum-Welch 学习；Viterbi 解码；在分词、词性标注、语音识别中的应用",
            ),
            (
                "第十五章 条件随机场",
                "判别式序列模型；线性链 CRF；P(Y|X)∝exp(Σw_k f_k(y,x))；势函数与配分函数 Z；"
                "与 HMM 的对比（标注偏置问题）；前向-后向算法；命名实体识别应用",
            ),
            (
                "第十六章 聚类",
                "K-means 目标 min Σ||x-μ_c||^2；k-means++ 初始化；肘部法与轮廓系数选 k；"
                "层次聚类；DBSCAN 的核心点、ε 与 MinPts；轮廓系数取值范围 [-1,1]",
            ),
            (
                "第十七章 降维",
                "维度灾难；PCA 流程（中心化→协方差矩阵→特征值分解→取前 k 个主成分）；方差解释率；"
                "PCA 与 SVD 的关系；监督降维 LDA；t-SNE 用于可视化的特点与局限",
            ),
            (
                "第十八章 模型评估指标",
                "混淆矩阵 TP/FP/FN/TN；准确率、精确率、召回率、F1=2PR/(P+R)；ROC 曲线的横纵轴与 AUC；"
                "PR 曲线适合类别不平衡；回归指标 MAE/MSE/RMSE/R²；按业务目标选指标",
            ),
            (
                "第十九章 超参数调优",
                "网格搜索；随机搜索在高维更高效；贝叶斯优化的代理模型与采集函数；学习曲线与验证曲线；"
                "嵌套交叉验证避免调参泄漏；调参的先后顺序",
            ),
            (
                "第二十章 常见坑与工程实践",
                "数据泄漏（目标编码、使用未来信息）；类别不平衡；特征尺度不一致；随机种子与可复现；"
                "把交叉验证结果当最终指标；分布漂移与上线监控；评测集被反复调参污染",
            ),
        ],
    ),
    "神经网络与深度学习笔记.txt": (
        "神经网络与深度学习",
        [
            (
                "第一章 神经元与多层感知机",
                "神经元=线性组合+非线性激活；单层感知机只能做线性分类；多层感知机与特征组合；"
                "万能近似定理；深度带来的层次化特征；参数量与计算量的估算",
            ),
            (
                "第二章 激活函数",
                "sigmoid 输出 (0,1)、导数 σ(1-σ)、两端饱和导致梯度消失；tanh 零中心；ReLU=max(0,z) 的"
                "单侧饱和与死亡 ReLU；LeakyReLU 与 GELU；softmax 输出概率；如何选择激活函数",
            ),
            (
                "第三章 前向传播与反向传播",
                "链式法则与计算图；前向缓存中间结果；反向传播递推 δ^l=(W^{l+1})^Tδ^{l+1}⊙σ'(z^l)；"
                "参数梯度 ∂L/∂W=δ(a)^T；反向计算量约为前向的 2 倍；数值梯度检验",
            ),
            (
                "第四章 损失函数",
                "MSE=(1/N)Σ(y-ŷ)^2；交叉熵 -Σy log p；softmax 配交叉熵时梯度为 p-y；标签平滑；"
                "Focal Loss 处理类别不平衡；二分类 BCE；损失函数必须与任务匹配",
            ),
            (
                "第五章 优化算法",
                "BGD、SGD 与 Mini-batch；动量更新 v=βv+(1-β)g；Nesterov 动量；AdaGrad 累积平方梯度；"
                "RMSProp；Adam 的一阶与二阶矩估计及偏差修正；AdamW 解耦权重衰减",
            ),
            (
                "第六章 学习率调度",
                "常数学习率；Step decay；余弦退火；warmup（前 5% 线性升温）；1cycle 策略；"
                "学习率过大会 loss 爆炸、过小则收敛慢；学习率查找器；与早停配合",
            ),
            (
                "第七章 参数初始化",
                "全零初始化的对称性问题；随机初始化与方差；Xavier 初始化适合 tanh/sigmoid；"
                "He 初始化适合 ReLU；正交初始化；偏置初始化为 0；初始化不当导致梯度消失或爆炸",
            ),
            (
                "第八章 正则化",
                "L2 权重衰减；L1 稀疏；Dropout 训练随机置零、推理缩放；Inverted Dropout；"
                "批归一化；数据增强；早停；标签平滑；正则强度与数据量、模型容量匹配",
            ),
            (
                "第九章 归一化层",
                "批归一化 BN 训练用 batch 统计、推理用滑动平均；BN 对 batch size 敏感；"
                "LayerNorm 按样本归一化适合 RNN/Transformer；RMSNorm；pre-norm 与 post-norm 的差别",
            ),
            (
                "第十章 卷积神经网络",
                "卷积的局部连接、参数共享与平移等变；输出尺寸 (H-F+2P)/S+1；最大池化与平均池化；"
                "感受野；1x1 卷积做通道变换；空洞卷积；一个卷积层参数量的计算例子",
            ),
            (
                "第十一章 经典 CNN 架构",
                "LeNet-5；AlexNet 引入 ReLU 与 Dropout；VGG 用 3x3 小卷积堆叠；GoogLeNet 的 Inception；"
                "ResNet 的残差 F(x)+x 与退化问题；MobileNet 的深度可分离卷积",
            ),
            (
                "第十二章 循环神经网络",
                "隐藏状态 h_t=tanh(W_x x_t+W_h h_(t-1)+b)；BPTT；梯度消失与爆炸来自连乘；梯度裁剪；"
                "LSTM 的遗忘门/输入门/输出门与细胞状态；GRU 的重置门与更新门；双向 RNN",
            ),
            (
                "第十三章 Seq2Seq 与注意力机制",
                "编码器-解码器结构；定长向量的信息瓶颈；teacher forcing 与 exposure bias；"
                "Bahdanau 注意力 α=softmax(score)；上下文向量；beam search；注意力解决长句对齐",
            ),
            (
                "第十四章 自编码器与 VAE",
                "自编码器的编码-解码与重构损失；瓶颈层；去噪自编码器；VAE 的隐变量 z~N(μ,σ^2)；"
                "重构损失+KL 散度；重参数化 z=μ+σ⊙ε；β-VAE；生成结果偏模糊的原因",
            ),
            (
                "第十五章 生成对抗网络",
                "生成器 G 与判别器 D 的极小极大博弈 min_G max_D E[log D]+E[log(1-D)]；纳什均衡；"
                "模式崩溃；WGAN 的 Earth Mover 距离；条件 GAN；GAN 训练的常用技巧",
            ),
            (
                "第十六章 训练技巧与工程实践",
                "梯度裁剪；混合精度 FP16 与 loss scaling；DataLoader 的 num_workers 与 pin_memory；"
                "batch size 与显存；梯度累积；checkpoint 与断点续训；DP 与 DDP 的区别",
            ),
            (
                "第十七章 过拟合与欠拟合诊断",
                "训练/验证 loss 曲线的四种形态；高偏差与高方差；数据增强不足；正则化过强；"
                "学习率问题；学习曲线；混淆矩阵与错误分析；先定位问题再调参",
            ),
            (
                "第十八章 迁移学习与微调",
                "预训练-微调范式；冻结层策略；差分学习率；灾难性遗忘；领域适配；小样本微调；"
                "特征提取与全量微调的适用条件；数据量决定微调深度",
            ),
            (
                "第十九章 深度学习工程实践",
                "PyTorch 训练循环的固定骨架；Dataset 与 DataLoader；保存 state_dict；随机种子与确定性；"
                "梯度检查点与显存优化；no_grad 推理；TorchScript/ONNX 导出",
            ),
            (
                "第二十章 常见坑",
                "BN 与过小 batch；学习率过大导致 NaN；标签错误；验证集泄漏；数据未打乱；"
                "忘记 zero_grad；训练与推理模式未切换；随机种子未固定导致不可复现",
            ),
        ],
    ),
    "大模型与Transformer笔记.txt": (
        "大模型与 Transformer",
        [
            (
                "第一章 从 RNN 到 Transformer",
                "序列建模的并行化难题；长距离依赖；注意力机制；Transformer 出自 2017 年论文 "
                "Attention Is All You Need；编码器-解码器结构；自回归生成的基本过程",
            ),
            (
                "第二章 自注意力机制",
                "Q=XW_Q、K=XW_K、V=XW_V；Attention(Q,K,V)=softmax(QK^T/√d_k)V；缩放项的作用；"
                "复杂度 O(n^2 d)；因果掩码；自注意力与交叉注意力的区别",
            ),
            (
                "第三章 多头注意力",
                "h 个头、每个头维度 d_k=d_model/h；各头独立投影后拼接再乘 W_O；多子空间表达；"
                "参数量约 4d^2；MQA/GQA 通过共享 KV 头减少 KV cache",
            ),
            (
                "第四章 位置编码",
                "正弦位置编码 PE(pos,2i)=sin(pos/10000^(2i/d))；为什么需要位置信息；可学习位置嵌入；"
                "RoPE 用旋转注入相对位置；ALiBi；外推能力对比",
            ),
            (
                "第五章 Transformer 整体结构",
                "编码器层=自注意力+FFN+残差+LayerNorm；解码器层=掩码自注意力+交叉注意力+FFN；"
                "FFN 隐层维度常为 4d；残差缓解梯度消失；pre-LN 与 post-LN 的训练稳定性",
            ),
            (
                "第六章 训练目标",
                "自回归语言模型 P(x)=ΠP(x_t|x_<t)；交叉熵损失；teacher forcing；"
                "困惑度 perplexity=exp(loss) 的含义；掩码语言模型 BERT 与 next-token 预测的区别",
            ),
            (
                "第七章 解码策略",
                "贪心解码；beam search 与束宽；温度系数 softmax(logits/T)；top-k 与 top-p 核采样；"
                "重复惩罚与长度惩罚；确定性与多样性的权衡；流式输出",
            ),
            (
                "第八章 分词器",
                "BPE 合并高频字符对；WordPiece 的 ## 前缀；SentencePiece 把空格转成 ▁；"
                "词表大小 3 万到 15 万；中文多字词与 OOV；BOS/EOS/PAD 等特殊 token；tokenizer 与模型绑定",
            ),
            (
                "第九章 预训练与微调范式",
                "预训练(自监督)→SFT(指令微调)→RLHF/DPO 对齐的三阶段；指令数据与 chat template；"
                "LoRA 微调；继续预训练做领域适配；数据质量比数量更重要",
            ),
            (
                "第十章 Scaling Law",
                "参数量 N、数据量 D、计算量 C≈6ND；Kaplan 幂律；Chinchilla 建议约 20 token/参数；"
                "涌现能力的争议；数据枯竭与高质量数据复用；小模型+好数据的路线",
            ),
            (
                "第十一章 长上下文",
                "位置外推；RoPE base 放大与插值；滑动窗口注意力；FlashAttention 的 IO 优化；"
                "KV cache 显存随上下文线性增长；PagedAttention；长文本评测的陷阱",
            ),
            (
                "第十二章 参数高效微调",
                "LoRA 用低秩分解 ΔW=BA；rank 与 alpha 的取值；QLoRA 的 4bit 量化与双量化；"
                "AdaLoRA；prefix tuning 与 adapter；显存估算；推理前合并权重",
            ),
            (
                "第十三章 量化与推理加速",
                "FP16/BF16、INT8、INT4；GPTQ/AWQ/GGUF 的差异；量化误差；vLLM 的连续批处理与 "
                "PagedAttention；投机解码；批处理与吞吐；上下文长度对成本的影响",
            ),
            (
                "第十四章 幻觉与对齐",
                "幻觉的定义与三类成因；RLHF 的 PPO 与奖励模型；DPO 的直接偏好优化；拒答与安全对齐；"
                "检索增强缓解幻觉；幻觉检测方法",
            ),
            (
                "第十五章 评测方法",
                "困惑度；MMLU、C-Eval、GSM8K 等基准；few-shot 设置；人工评测；LLM-as-judge 的偏差；"
                "数据污染与去污染；领域定制评测集；指标设计要贴合业务",
            ),
            (
                "第十六章 推理 API 与流式输出",
                "OpenAI 兼容协议与 messages 结构；temperature、top_p、max_tokens 参数；SSE 事件流；"
                "首 token 延迟；token 计费；重试与超时；思考模式对延迟的影响",
            ),
            (
                "第十七章 主流大模型架构",
                "DeepSeek-V3 的 MoE（671B 总参、37B 激活）与 MLA 多头潜在注意力；GQA；"
                "Llama 系列 decoder-only 结构；Mixtral 的稀疏专家；路由与负载均衡",
            ),
            (
                "第十八章 指令微调数据",
                "数据来源：人工标注、蒸馏、合成；质量过滤（去重、长度、安全）；多样性；指令格式统一；"
                "数据配比；评测集隔离；合成数据的风险与核查",
            ),
            (
                "第十九章 部署与成本",
                "显存≈参数量×精度字节数；并发与批处理；KV cache 与前缀缓存；成本=tokens×单价；"
                "蒸馏小模型；推理监控与限流",
            ),
            (
                "第二十章 常见坑",
                "系统提示过长造成的 token 浪费；输出截断；温度过高导致不稳定；评测数据泄漏；"
                "提示注入；上下文顺序影响结果；模型幻觉不核对事实",
            ),
        ],
    ),
    "RAG与Agent应用实践.txt": (
        "RAG 与 Agent 应用实践",
        [
            (
                "第一章 RAG 总览",
                "检索增强生成（RAG）=索引→检索→生成；解决知识时效、私有知识与幻觉；"
                "三类失败模式：检索失败、上下文噪声、生成不忠实；与微调的对比；成本构成",
            ),
            (
                "第二章 文档解析",
                "PDF 文字层与扫描件 OCR；表格与版式；UTF-8/GBK 编码；页码元数据；清洗页眉页脚与乱码；"
                "解析质量决定 RAG 上限",
            ),
            (
                "第三章 切块策略",
                "chunk_size 与 chunk_overlap 的作用；中文按句号与换行切；语义切块与按标题切块；"
                "父子块；小块提升精度、大块提升召回；切块边界效应；不要一刀切固定长度",
            ),
            (
                "第四章 嵌入模型",
                "bge-small-zh 的 512 维向量；对称与非对称检索；query 侧指令前缀；向量归一化；"
                "余弦相似度；中文嵌入模型选型；换嵌入模型必须重建索引",
            ),
            (
                "第五章 向量库",
                "Chroma 的基本概念；HNSW 图索引；cosine 空间距离=1-相似度；持久化目录；"
                "元数据过滤；集合与增删改；内存库与持久库的差别",
            ),
            (
                "第六章 相似度阈值与 top-k",
                "相似度=1-余弦距离；阈值过滤的作用；阈值过高导致误拒、过低引入噪声；"
                "k 太小漏召回、太大噪声多；阈值与 k 的联合调优；拒答策略",
            ),
            (
                "第七章 混合检索与重排",
                "BM25 稀疏检索；向量稠密检索；RRF 倒数排名融合；cross-encoder 重排（如 bge-reranker）；"
                "两阶段检索的延迟与成本",
            ),
            (
                "第八章 Query 改写",
                "多查询扩展；HyDE 假设文档嵌入；关键词抽取；指代消解；口语化问题改写成术语；"
                "查询分类；改写的额外成本",
            ),
            (
                "第九章 上下文组装与引用",
                "[S1] 编号引用的做法；来源文件名与页码；片段去重；token 预算与截断；按相关性排序；"
                "提示词中的引用约束；引用错位问题",
            ),
            (
                "第十章 RAG 评测",
                "检索指标 recall@k、precision@k、MRR、nDCG@k、MAP 的定义；答案指标：引用支撑率、"
                "拒答准确率、首 token 延迟；金标 span 标注；消融实验设计；badcase 分析",
            ),
            (
                "第十一章 拒答",
                "知识库外问题的识别；基于相似度阈值的拒答；用 LLM 判定是否有依据；误拒率指标；"
                "拒答话术设计；评测集中必须包含库外问题；阈值调优要用数据说话",
            ),
            (
                "第十二章 Agent 与 ReAct",
                "Agent=LLM+工具+循环；ReAct 的 Thought-Action-Observation 循环；工具选择；终止条件；"
                "递归步数上限；死循环与工具误用两类失败模式",
            ),
            (
                "第十三章 LangChain 与 LangGraph",
                "create_agent 组装；用 @tool 定义工具；中间件做监控；checkpointer 维护多轮记忆；"
                "thread_id 隔离会话；stream_mode=messages 的流式输出；图状态与状态转移",
            ),
            (
                "第十四章 工具设计",
                "工具描述决定调用准确率；参数 schema 与类型；出错时返回文本而不是抛异常；"
                "幂等性；超时；返回结果长度控制；工具数量与选择难度",
            ),
            (
                "第十五章 多轮记忆",
                "会话 thread_id；滑动窗口；摘要记忆；长期记忆；上下文长度限制；记忆污染；会话隔离",
            ),
            (
                "第十六章 流式输出与延迟",
                "SSE 流式协议；首 token 延迟 TTFT；总响应时间；工具调用会拉长延迟；并行工具调用；"
                "缓存；用户感知优化；把延迟纳入评测指标",
            ),
            (
                "第十七章 提示工程与提示注入",
                "系统提示分层；引用规则；少样本示例；拒答规则；提示注入攻击；资料中夹带指令；"
                "输出格式约束；提示词的回归测试",
            ),
            (
                "第十八章 成本与性能优化",
                "嵌入结果缓存；批量 embedding；检索并行；LLM 响应缓存；用小模型做改写/分类；"
                "上下文裁剪；单位请求成本测算",
            ),
            (
                "第十九章 常见坑",
                "切块过大导致检索失焦；阈值不当造成误拒；引用编号错位；生成内容超出资料；"
                "评测集泄漏；只测 happy path；忽略延迟与成本",
            ),
            (
                "第二十章 可观测与回归",
                "结构化日志；链路追踪；检索命中率监控；badcase 库；离线评测回归；A/B 实验；指标看板",
            ),
        ],
    ),
}


def main(argv: list[str]) -> int:
    force = "--force" in argv
    only = ""
    if "--only" in argv:
        only = argv[argv.index("--only") + 1] if argv.index("--only") + 1 < len(argv) else ""

    targets = [name for name in OUTLINES if not only or name.startswith(only)]
    if not targets:
        print(f"未匹配到语料：{only}", flush=True)
        return 1
    for name in targets:
        title, sections = OUTLINES[name]
        build_file(name, title, sections, force=force)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
