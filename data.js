const chapters=[]
function section(title,desc,rows){
chapters.push({title,desc,items:rows.trim().split('\n').map(line=>line.split('~'))})
}
const r=String.raw
section('易混缩写','MSE 和 MAE 衡量预测偏差。MLE 用来估计参数，EMA 用来平滑一串数值。',r`
MSE~均方误差~\frac1n\sum_i e_i^2~残差越大，平方后对平均值的影响越大。~Mean Squared Error
MAE~平均绝对误差~\frac1n\sum_i |e_i|~每多偏离一个单位，单项损失就增加 1。~Mean Absolute Error
MLE~最大似然估计~\hat\theta=\arg\max_\theta\sum_i\log p_\theta(x_i)~给定独立观测 xᵢ，选出使数据似然最大的参数 θ。~Maximum Likelihood Estimation
EMA~指数移动平均~m_t=\beta m_{t-1}+(1-\beta)x_t~用当前值 xₜ 更新上次的均值。β 越接近 1，更新越慢。~Exponential Moving Average
`)
section('符号与记法','先看作者怎样定义符号。同一个上横线，放在样本和编码器上可能有不同含义。',r`
Hat~帽子与估计值~\hat y=f_{\hat\theta}(x)~输入 x 后，模型用估计参数 θ̂ 算出预测值 ŷ。论文也常用帽子标记单位向量。~hat ^ 预测
Bar~上横线与平均值~\overline E_\theta=\frac1n\sum_i E_\theta(x_i)~若 Eθ 给每个样本打分，左边可以表示 n 个分数的平均值。这个等式给出了一种定义。~bar overline 横杠
EMA~上横线与目标网络~E_\theta(x),\quad\overline E_\theta(x)=E_{\bar\theta}(x)~若文中用 θ̄ ← βθ̄ + (1−β)θ 更新教师参数，带横线的 E 表示教师编码器。它先平均参数，再计算输出。单看横线无法确定更新规则。~teacher momentum target
sg~停止梯度~\operatorname{sg}(x)=x,\quad\frac{\partial\operatorname{sg}(x)}{\partial x}:=0~前向保留 x 的值，自动微分在反向时将这条路径的梯度设为零。对 (a−sg(b))²，a 收到 2(a−b)，b 从这一项收到 0。~stop gradient detach 阻止梯度
Tilde~波浪号~\tilde x=x+\epsilon,\quad x\sim p~上方的波浪号在这里表示加了噪声 ε 的样本。写在中间时表示 x 服从分布 p。~sim 采样
Star~星号与最优解~\theta^*\in\arg\min_\theta L(\theta)~L 是目标函数。min 给最小函数值，arg min 给达到它的参数集合。星号标出其中一个解。~argmin argmax
∇~梯度与偏导数~\nabla_\theta L=(\partial L/\partial\theta_j)_j~每个分量描述只改变第 j 个参数时损失的局部变化率。负梯度指向欧氏距离下局部下降最快的方向。~nabla partial
⊙~逐元素乘法~(a\odot b)_i=a_i b_i,\quad a^\top b=\sum_i a_i b_i~两个同长列向量逐元素相乘得到向量。再把各项加起来，就得到内积这个标量。~Hadamard 转置
𝟙~指示函数~\mathbf1[y=\hat y]\in\{0,1\}~真实类别 y 与预测类别相同时取 1，否则取 0。对所有样本取平均就得到准确率。~indicator
∝~正比~p(x)\propto e^{-E(x)}~两边相差一个与 x 无关的正常数。离散情形下，把每个权重除以权重总和就得到概率。~propto
‖·‖~范数~\|x\|_p=(\sum_i |x_i|^p)^{1/p}~p 至少为 1。取 1 得到绝对值之和，取 2 得到欧氏长度。范数右上角的平方表示再平方。~norm L1 L2 双竖线
`)
section('概率与统计','读概率式时，先找随机变量，再看哪些量已知，哪些参数需要估计。',r`
,~逗号与联合概率~p(x,y)=p(x\mid y)p(y)~逗号在 p(x, y) 中读作“且”。竖线 ∣ 读作“在……条件下”，右边写已知条件，左边写想求的事件。<br><br>例如，A 表示堵车，B 表示下雨，C 表示正值早高峰。100 次路况记录中有 20 次下雨，其中 12 次堵车。<br><br>p(A, B) 是下雨且堵车的概率，等于 12/100 = 12%。p(A ∣ B) 是已知下雨时堵车的概率，只看下雨的 20 次记录，得到 12/20 = 60%。所以 60% × 20% = 12%。<br><br>p(A ∣ B, C) 中的逗号列出两个已知条件。只看下雨的早高峰，求其中堵车的比例。~comma ，
;~分号与参数~p(y\mid x;\theta)=p_\theta(y\mid x)~这里 x 是已知输入，θ 是模型参数。分号用来区分两者。不同作者也会用逗号列出参数。~semicolon ；
|~竖线与条件概率~P(A\mid B)=\frac{P(A\cap B)}{P(B)}~只在 B 发生的样本中统计 A 的比例。分母必须大于 0。~given
Bayes~贝叶斯公式~p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}~先验描述看数据 D 前对参数的判断。乘上似然，再除以数据的边缘概率，得到后验。~posterior prior
MAP~最大后验估计~\hat\theta=\arg\max_\theta[\log p(D\mid\theta)+\log p(\theta)]~比 MLE 多了先验项。零均值各向同性高斯先验对应负对数目标中的平方范数惩罚。~maximum a posteriori
Σ~边缘化~p(x)=\sum_y p(x,y)~把离散变量 Y 的所有可能值对应的联合概率相加。连续变量用积分。~marginal
𝔼~期望~\mathbb E_{x\sim p}[f(x)]=\sum_x p(x)f(x)~离散分布下，按出现概率给每个函数值加权。下标说明从哪里采样。~expectation E
Var~方差与标准差~\mathrm{Var}(X)=\mathbb E[(X-\mu)^2]=\sigma^2~μ 是总体均值，σ 是标准差，与 X 单位相同。用独立同分布样本的均值代替 μ 时，常用 n−1 作分母来无偏估计总体方差。~std SD
SE~均值的标准误~\widehat{\mathrm{SE}}(\bar X)=s/\sqrt n~对 n 个独立同分布观测，s 是样本标准差。同一视频的相邻帧通常相关，直接按帧数计算可能低估不确定性。~standard error
𝒩~正态分布~X\sim\mathcal N(\mu,\sigma^2)~第二个参数通常写方差。若用标准正态噪声 ε 生成样本，计算 μ + σε 时乘的是标准差。~Gaussian 高斯
⊥~条件独立~X\perp\!\!\!\perp Y\mid Z~给定 Z 后，知道 Y 的值不会改变 X 的条件分布。两个变量相关系数为零时仍可能存在非线性依赖。~independence
`)
section('标准化与归一化','同一组数 [2, 4, 6] 可以变成很多形式。先确定沿哪个维度统计，再看变换后保留了什么。',r`
Center~中心化~x'=x-\mu~减去均值 μ 后得到 [−2, 0, 2]。数据之间的距离保持不变。~centering
Z-score~标准化~z=(x-\mu)/\sigma~按特征减去训练集均值，再除以非零标准差。按总体标准差计算，示例约为 [−1.225, 0, 1.225]。验证集沿用训练集统计量。~standardization
MinMax~区间归一化~x'=(x-a)/(b-a)~a 和 b 是训练集最小值和最大值，要求 b 大于 a。示例变成 [0, 0.5, 1]。新样本可能超出这个区间。~normalization
L2~单位化~u=x/\max(\|x\|_2,\epsilon)~取 x = [2, 4, 6]。先算平方和 2² + 4² + 6² = 4 + 16 + 36 = 56，再开平方得到向量长度 √56 ≈ 7.483。每个分量除以这个长度，得到约 [0.267, 0.535, 0.802]。ε 是防止除零的小正数。原向量长度超过 ε 时，结果的长度为 1。~normalize
White~白化~z=(\Sigma+\epsilon I)^{-1/2}(x-\mu)~Σ 是协方差矩阵，I 是单位矩阵。白化还会去除线性相关。Σ 可逆且 ε 为零时，输出协方差为单位矩阵。~whitening
Reg~正则化~J=L+\lambda\|w\|_2^2~给损失 L 加一项，惩罚过大的权重 w。λ 控制惩罚强度。这个操作改变训练目标。~regularization
BN~批归一化~y=\gamma\frac{x-\mu_B}{\sqrt{v_B+\epsilon}}+\beta~训练卷积网络时，每个通道跨批次和空间位置算均值 μ 和方差 v。γ 和 β 是可学习的缩放和平移量。推理时通常用累计统计量。~BatchNorm
LN~层归一化~y_i=\gamma_i(x_i-\mu)/\sqrt{v+\epsilon}+\beta_i~在 Transformer 中，每个 token 单独沿特征维算均值 μ 和方差 v。i 标记特征，γ 和 β 分别控制缩放和平移，ε 防止除零。~LayerNorm
RMS~均方根归一化~y_i=\frac{g_i x_i}{\sqrt{\frac1d\sum_j x_j^2+\epsilon}}~对 d 个特征直接算平方均值，省去减均值这一步。g 是可学习的缩放量，ε 保证分母为正。~RMSNorm
`)
section('损失函数','图中固定其他变量，只改变横轴上的量。回归图画单个样本的损失，批次训练时通常再取平均。',r`
MSE~平方损失~\ell(e)=e^2~e = 预测值 − 真值。残差翻倍，损失变为四倍。对样本取平均得到 MSE。~Mean Squared Error~sq
MAE~绝对损失~\ell(e)=|e|~e 是有符号残差。远离零点时斜率的绝对值始终为 1。零点不可导，训练时可选次梯度 0。~Mean Absolute Error L1~abs
Huber~分段回归损失~\ell=\frac12 u^2+\delta(|e|-u),\quad u=\min(|e|,\delta)~e 是残差，δ 是切换点。图中 δ 取 1，靠近零时用平方，大偏差区间线性增长。~鲁棒~huber
BCE~二元交叉熵~-[y\log p+(1-y)\log(1-p)]~y 是 0 或 1，p 是正类概率。图中 y 取 1。模型越确信样本属于负类，损失越高。~Binary Cross Entropy~prob
CE~多类交叉熵~L=-\sum_k y_k\log p_k~k 表示类别，y 是目标分布，p 是预测分布。图中目标为独热标签，横轴是真实类别的预测概率。~Cross Entropy NLL~prob
Focal~焦点损失~L=-(1-p_t)^\gamma\log p_t~pₜ 是真实类别的预测概率。图中 γ 取 2，容易分类的样本贡献更小。这里省略类别权重。~Focal Loss~focal
Hinge~合页损失~L=\max(0,1-yz)~y 取正负 1，z 为分类分数。横轴是两者乘积，达到 1 之后损失为零。~SVM~hinge
KL~相对熵~D_{\rm KL}(p\|q)=\sum_i p_i\log(p_i/q_i)~p 是目标分布，q 是近似分布。图中两者都是伯努利分布，目标正类概率固定为 0.7，横轴是 q 的正类概率。交换顺序通常会改变结果。~Kullback Leibler 散度~kl
Cos~余弦损失~1-\frac{a^\top b}{\|a\|_2\|b\|_2}~a 和 b 是非零向量。横轴是夹角的弧度值。两个向量方向相同时损失为零，长度可以不同。~cosine~cos
NCE~对比损失~L=-\log\frac{e^{s_+/\tau}}{e^{s_+/\tau}+\sum_j e^{s_j/\tau}}~s₊ 是正样本相似度，sⱼ 是负样本相似度。图中只有一个负样本，分数为 0，温度参数 τ 取 0.2。~InfoNCE contrastive~nce
Triplet~三元组损失~L=\max(0,d_+-d_-+m)~d₊ 和 d₋ 分别是锚点到正负样本的距离。图中间隔 m 取 1。负样本至少远 1 个单位时，损失为零。~margin~trip
Dice~分割重叠损失~L=1-\frac{2\sum_i p_i y_i}{\sum_i p_i+\sum_i y_i}~pᵢ 是像素前景概率，yᵢ 是二值标签。图中只有一个前景像素。两者全空时需另定规则。~segmentation~dice
`)
section('激活函数','x 表示输入，纵轴表示输出。把指针移到曲线上可以查看坐标。Softmax 展示两个类别中的第一个。',r`
ReLU~修正线性单元~f(x)=\max(0,x)~负输入输出 0，正输入保持原值。整个负半轴的梯度都为零。~Rectified Linear Unit~relu
Leaky~带泄漏的 ReLU~f(x)=\max(\alpha x,x)~α 是负半轴斜率，图中取 0.1。负输入仍然可以传递梯度。~Leaky ReLU~leaky
Sigmoid~逻辑函数~\sigma(x)=1/(1+e^{-x})~e 是自然对数的底。输入 0 时输出 0.5，两端逐渐接近 0 和 1。~logistic~sig
Tanh~双曲正切~\tanh x=\frac{e^x-e^{-x}}{e^x+e^{-x}}~e 是自然对数的底。输出介于 −1 与 1 之间，原点斜率为 1。~tanh~tanh
GELU~高斯误差线性单元~f(x)=x\Phi(x)~Φ 是标准正态分布的累积分布函数。例如输入 1 时，输出约为 0.841。~Gaussian Error Linear Unit~gelu
SiLU~自门控激活~f(x)=x\sigma(x)~σ 是 Sigmoid 函数。输入 −1 时输出约 −0.269。~Swish~silu
ELU~指数线性单元~f(x)=\max(x,0)+\alpha(e^{\min(x,0)}-1)~α 控制负半轴的饱和值。图中取 1，输入很小时输出趋近 −1。~exponential~elu
Softplus~平滑的正部函数~f(x)=\log(1+e^x)~log 是自然对数。输出恒正，导数是 Sigmoid，常用来生成正的尺度参数。~softplus~soft
Softmax~类别概率~p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}~z 是各类别的原始分数，i 是要看的类别，j 遍历所有类别。图中输入为 (x, 0)，第一个概率等于 Sigmoid(x)。~logits~sig
Mish~平滑非单调激活~f(x)=x\tanh(\log(1+e^x))~tanh 表示双曲正切，括号内是 Softplus。输入很小时，函数从负侧趋近零。~mish~mish
`)
section('模型训练','阅读视觉模型论文时，可以沿着输入图像、特征向量和训练目标往下看。',r`
Patch~图像分块~N=(H/P)(W/P)~高 H、宽 W 的图像按边长 P 无重叠分块，假设都能整除。224 × 224 的图像用 14 × 14 的块得到 256 个图像 token，另加的特殊 token 单独计算。~ViT DINOv2
Attn~缩放点积注意力~A=\mathrm{softmax}(QK^\top/\sqrt{d_k}),\quad Y=AV~Q 是查询，K 是键，二者每行有 dₖ 个分量。每行分数经 softmax 得到权重，再对值矩阵 V 的各行加权求和。~attention Transformer
Probe~线性探针~\hat y=Wf(x)+b~固定编码器 f，只训练矩阵 W 和偏置 b。在独立测试集上预测准确，说明能从这些特征线性读出目标。原模型是否使用该信息还需要干预实验。~linear probe
SGD~随机梯度下降~\theta_{t+1}=\theta_t-\eta g_t~gₜ 是当前小批次的损失梯度，η 是学习率。更新时沿梯度反方向移动。~learning rate
Adam~一阶矩与二阶矩~m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2~m 平滑梯度，v 平滑逐元素平方后的梯度。两个 β 决定旧值权重。Adam 校正初始偏差后，用一阶矩除以二阶矩的平方根加小常数来确定更新方向和尺度。~optimizer EMA
`)
section('评价指标','二分类中，TP 和 TN 分别表示判对的正例数和负例数，FP 是误报数，FN 是漏报数。计算比值前要检查分母是否为零。',r`
IoU~交并比~\mathrm{IoU}=|A\cap B|/|A\cup B|~A 和 B 分别是预测区域与标注区域。竖线表示面积。交集 30、并集 50 时得分为 0.6。并集为空时要说明约定。~segmentation detection
P / R~精确率与召回率~P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN}~TP 是正确检出的正例数，FP 是误报数，FN 是漏报数。检出 10 个，其中 8 个正确，另漏掉 4 个，则精确率为 80%，召回率约为 67%。~precision recall
F1~调和平均~F_1=2PR/(P+R)~P 是精确率，R 是召回率。两者相差很大时，较低的一项会明显拉低 F1。两者都为零时常约定得分为零。~score
R²~决定系数~R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}~在同一评估集上，用预测值 ŷ 和直接预测真值均值 ȳ 比较。得分为负时，模型的平方偏差总和更大。真值恒定时分母为零。~R2 regression
Acc~准确率~\frac{TP+TN}{TP+TN+FP+FN}~全部样本中判对的比例。若 100 个样本只有 1 个正例，全部预测为负也能得到 99%，此时召回率为 0。~accuracy
TNR~特异度~TN/(TN+FP)~实际负例中被正确排除的比例。100 个负例有 3 个误报，特异度就是 97%。~specificity
FPR~假阳性率~FP/(FP+TN)=1-\mathrm{TNR}~实际负例中被误判为正的比例。分母包含所有实际负例，和精确率使用的分母不同。~false positive rate
BA~平衡准确率~(\mathrm{Recall}+\mathrm{TNR})/2~二分类时，分别算出两类的召回率再取平均。即使正例只有 1%，两类在结果中也各占一半。~balanced accuracy
AUROC~ROC 曲线下面积~\int_0^1 \mathrm{TPR}(u)\,du~改变分类阈值，横轴 u 是假阳性率，纵轴是真阳性率，也就是召回率。随机排序的期望得分为 0.5。~AUC ROC
AP~平均精确率~\sum_k (R_k-R_{k-1})P_k~按分数从高到低逐步纳入预测，P 和 R 是每一步的精确率和召回率。这里按召回率增量加权。检测评测还常用插值版本。~average precision
mAP~各类平均精确率~\frac{1}{C}\sum_{c=1}^C AP_c~先对每一类计算 AP，再对 C 个类别取平均。检测任务要说明 IoU 阈值。AP50 固定为 0.50，COCO 主指标还会对 0.50 至 0.95 的十个阈值取平均。~mean average precision
Dice~分割重叠系数~2|A\cap B|/(|A|+|B|)~A 是预测区域，B 是标注区域。交集面积为 30、两者面积之和为 80 时，Dice 为 0.75。两个区域都为空时需约定得分。~DSC
mIoU~平均交并比~\frac1C\sum_{c=1}^C\mathrm{IoU}_c~对 C 个类别分别计算交并比后取平均。比较两组分割结果时，检查是否计入背景类和缺失类别。~mean intersection over union
RMSE~均方根误差~\sqrt{\frac1n\sum_i(\hat y_i-y_i)^2}~对 n 个预测值与真值的差先平方、再平均，最后开平方。若位置以像素表示，RMSE 的单位也是像素。~root mean squared error
MAPE~平均绝对百分比误差~\frac{100\%}{n}\sum_i\left|\frac{\hat y_i-y_i}{y_i}\right|~用每个真值的大小衡量相对偏差。真值为零时无定义，接近零时小偏差也会产生很大的百分比。~mean absolute percentage error
ADE~平均位移误差~\frac1T\sum_{t=1}^T\|\hat p_t-p_t\|_2~对未来 T 帧，逐帧计算预测位置与真实位置的欧氏距离，再取平均。距离为 1、2、6 像素时，ADE 为 3 像素。~average displacement error
FDE~终点位移误差~\|\hat p_T-p_T\|_2~只计算最后一帧的预测位置与真实位置之间的距离。沿用 1、2、6 像素的例子，FDE 为 6 像素。~final displacement error
PSNR~峰值信噪比~10\log_{10}(L^2/\mathrm{MSE})~L 是允许的最大像素值，8 位图像常取 255。MSE 是两幅图的像素均方误差。若它减半，PSNR 约增加 3.01 dB。~peak signal to noise ratio
`)
