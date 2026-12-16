在大模型推理与训练中，绝大多数算力与参数都集中在线性层（Linear / Dense 层）的矩阵乘加（GEMM，General Matrix Multiplication）上。要准确推导每一层的 GEMM 尺寸、参数量、计算量（FLOPs）与访存量（Bytes），必须先统一符号约定，再把激活张量折叠为二维矩阵。

---

## 一、 符号约定与 GEMM 统一公式

设单层 Transformer 的核心超参数如下：

* $B$：批次大小（Batch Size）
* $S$：序列长度（Sequence Length；Prefill 阶段 $S$ 为输入长度，Decode 阶段通常每个请求单步生成 $1$ 个新 Token，即 $S_{\text{dec}} = 1$）
* $T = B \times S$：当前步参与计算的**总 Token 数**（常作为 GEMM 的 $M$ 维度）
* $d_{\text{model}}$（或 $h$）：隐藏层维度（Hidden Size）
* $n_h$：Query 注意力头数（Number of Attention Heads）
* $n_{kv}$：Key / Value 注意力头数（多头注意力MHA 中 $n_{kv} = n_h$；分组查询注意力GQA 中 $1 < n_{kv} < n_h$；多查询注意力MQA 中 $n_{kv} = 1$）
* $d_h$：每个注意力头的维度（Head Dimension，通常 $d_h = d_{\text{model}} / n_h$，部分模型如 DeepSeek MLA 或特殊配置会独立设置 $d_h$）
* $d_{\text{ff}}$（或 $d_{\text{intermediate}}$）：前馈网络（FFN）中间隐藏层维度（传统 ReLU/GELU FFN 通常为 $4 d_{\text{model}}$；SwiGLU 门控 FFN 常见约为 $\frac{8}{3} d_{\text{model}}$ 并对齐到 128 或 256 的倍数）

在 PyTorch 中，线性层对三维输入 $X \in \mathbb{R}^{B \times S \times K}$ 执行 $Y = X W^\top + b$（偏置 $b$ 在现代大模型中常省略）。在硬件与 BLAS/cuBLAS 视角下，我们把前两维合并为 $M = B \times S$，将其视为标准二维矩阵乘法：

$$C_{(M, N)} = A_{(M, K)} \times B_{(K, N)}$$

其中权重矩阵形状为 $(K, N)$（若按 PyTorch `nn.Linear.weight` 存储形状则为 $(N, K)$，元素总数完全相同，均为 $K \times N$）。在**不考虑偏置与激活函数**时，一次前向 GEMM 的标准计算量与访存量公式为：

* **乘加次数（MACs）：** $M \times K \times N$
* **浮点运算量（FLOPs，1 次乘 + 1 次加计为 2 FLOPs）：**

$$\text{FLOPs}_{\text{GEMM}} = 2 \times M \times K \times N$$

* **仅读输入 $A$、读权重 $B$、写输出 $C$ 的理想最少访存字节数（设每元素占 bytes_per_elem 字节）：**

<img width="645" height="50" alt="dcf490c3-cc2f-477d-8912-712678987c46" src="https://github.com/user-attachments/assets/9577cf69-71d8-48f3-ba32-d16e1bc33110" />



* **理想算术强度（Arithmetic Intensity，不计缓存复用与权重跨 Batch 复用）：**

当 K 较大时：

<img width="870" height="80" alt="9ada7dbb-e5b8-4a58-9558-34e037ebe495" src="https://github.com/user-attachments/assets/be88619f-0a6a-415a-a6f2-3ca52a965d58" />


从这个近似式可以看出：当 $M$ 很小（如 Decode 阶段 $B=1, S=1 \Rightarrow M=1$）时，<img width="101" height="39" alt="4cb50aaa-51f0-4c7f-a432-f6b8bfeb365e" src="https://github.com/user-attachments/assets/7bed3b56-bbdc-4009-a723-78966dbc9fac" />，算术强度极低，必然受限于**显存带宽**；当 $M$ 增大（如大 Batch 或长 Prefill）时，算术强度随 $M$ 提升，逐步向**计算受限**靠拢。

**注1：算术强度**：也常称计算强度 / Operational Intensity，指**每从内存搬运 1 字节（Byte）数据，能执行多少次浮点运算（FLOPs）**。它是判断计算任务是受限于**访存带宽**还是**算力上限**的核心指标。

$$\text{Arithmetic Intensity} = \frac{\text{Total FLOPs}}{\text{Bytes Accessed}}$$

---

### 为什么算术强度决定性能瓶颈？

在 GPU 或加速器上，计算单元很快，但从显存读取数据需要时间。把算术强度放进 **Roofline 模型**中看，横轴是算术强度，纵轴是实际吞吐（FLOP/s）：
<img width="1180" height="630" alt="6774bdb1-4920-4ec7-8b71-c33db76014f3" src="https://github.com/user-attachments/assets/cdf5d42f-e8d0-4f66-a36b-da36532fddec" />


* **访存受限（Memory-bound，算术强度较低）**：算力单元经常“等数据”，实际吞吐受限于内存带宽（斜线区间）。例如逐元素操作、LayerNorm、Softmax 或大模型推理的 Decode 阶段。
* **算力受限（Compute-bound，算术强度较高）**：数据复用充分，算力单元满载运行，实际吞吐受限于峰值算力（水平线区间）。例如大尺寸矩阵乘法（GEMM）或大模型训练/推理的 Prefill 阶段。
* **拐点（Ridge Point）**：硬件峰值算力与内存带宽的比值（PeakFLOP/s / Bandwidth）。算术强度高于拐点倾向于算力受限，低于拐点则倾向于访存受限。


---

### 如何提升算术强度？

1. **算子融合（Operator Fusion）**：把相邻操作合并，中间结果留在寄存器或共享内存，避免反复写回显存再读出。
2. **分块与数据复用（Tiling / Blocking）**：利用 SRAM、L2/L1 Cache 或 Shared Memory 提高块内复用率。
3. **增大 Batch Size / 序列长度**：在推理或矩阵计算中摊薄权重读取的字节开销。
4. **低精度量化（如 FP16/BF16/FP8/INT4）**：减少单次搬运的字节数；若计算量不变，访存字节下降会使算术强度升高（同时要注意不同精度对应的硬件峰值算力也会变化）。

---
**注2：FLOPs和FLOPS的区别**：**FLOPs**（小写的 **s** 是复数）指**总浮点运算次数**，衡量计算量大小；**FLOPS**（大写的 **S** 是 Per Second）指**每秒浮点运算次数**，衡量算力或硬件性能速度。

## 二、 注意力模块线性层：QKV 投影与 O 投影

注意力模块包含将输入映射为 Query、Key、Value 的投影层，以及将多头拼接结果映射回隐藏维度的输出投影层（O 投影）。
<img width="940" height="625" alt="ebe47f50-2132-4afc-9010-c22fd7f3dae3" src="https://github.com/user-attachments/assets/3b97e700-ecb1-4048-a6f2-750fc88955c6" />

如上图所示，输入序列经线性层拆分为多头进入 Scaled Dot-Product Attention，合并后再经过输出线性层（Linear）映射回原始维度。

### 1. Q、K、V 投影（独立或合并 GEMM）

<img width="606" height="605" alt="c1aea2fa-6f20-405d-aea4-cac6cf910d8a" src="https://github.com/user-attachments/assets/b9a745f5-9cdf-4926-95c0-16b3ead4b40b" />




**工程合并写法（Fused QKV）：**
在推理引擎或训练框架中，常把 $W_Q, W_K, W_V$ 沿输出通道拼接为一个大矩阵 $W_{QKV}$，此时：

* $M = B \cdot S$
* $K = d_{\text{model}}$
* $N_{QKV} = (n_h + 2 n_{kv}) \cdot d_h$

**注3：上式中2的来由**：因为注意力投影中同时包含了 **Key ($K$)** 和 **Value ($V$)** 两个矩阵，且它们各自的注意力头数都等于 $n_{kv}$。工程上把 $W_Q, W_K, W_V$ 沿输出维度拼接成一个大权重矩阵 $W_{QKV}$。拼接后的总输出列数 $N_{QKV}$ 就是三者输出维度之和：

$$N_{QKV} = \underbrace{n_h \cdot d_h}_{W_Q\text{ 维度}} + \underbrace{n_{kv} \cdot d_h}_{W_K\text{ 维度}} + \underbrace{n_{kv} \cdot d_h}_{W_V\text{ 维度}}$$

合并同类项后即得到：

$$N_{QKV} = (n_h + 2n_{kv}) \cdot d_h$$

#### 三种注意力机制下的特例
<img width="828" height="170" alt="8ca23a2a-eaa9-4331-bd7e-7bb1aac380cb" src="https://github.com/user-attachments/assets/bcee9cf5-fc82-4236-8169-286822498e60" />



合并成一个大 GEMM 可以减少 Kernel 启动开销，让三个投影共享同一份输入矩阵 $X$ 的读取，并提升GEMM的并行效率。总参数量与总 FLOPs 等于三者之和：

<img width="490" height="100" alt="c531cce1-6f63-4fff-8995-98e5f12bffff" src="https://github.com/user-attachments/assets/c3c279f9-efd6-49a5-a080-d3bfbe09cc65" />


<img width="880" height="100" alt="1ea8b550-baf9-4bed-bc93-7994a257e815" src="https://github.com/user-attachments/assets/57693e34-0392-452e-b4f6-2541ed1f152e" />


### 2. O 投影（Output Projection，Wo）

注意力计算完成后，各头输出经拼接与维度整理，回到形状 $(B, S, n_h \cdot d_h)$，展平为 $M = B \cdot S$、<img width="149" height="29" alt="4a0b9fdf-2d79-4cc7-97e6-c866dca0f4f8" src="https://github.com/user-attachments/assets/64facb16-b45a-4ee2-b759-9fb717819b52" />的输入矩阵，再映射回模型隐藏维度 $N_O = d_{\text{model}}$：

<img width="585" height="190" alt="9717948f-0bf3-4d62-bed8-c851c3c9d24e" src="https://github.com/user-attachments/assets/062482db-0941-46b9-a986-89d80d82404d" />


可见，只要 $n_h d_h = d_{\text{model}}$，O 投影的 GEMM 尺寸与 Q 投影完全对称（K 与 N 互换），参数量与 FLOPs 相同。

---

## 三、 前馈网络线性层：FFN 门控与升降维

现代主流 LLM普遍采用带门控机制的 SwiGLU 前馈网络，取代早期的两层 ReLU/GELU FFN。
<img width="1131" height="636" alt="9505ee83-8d20-4a84-a456-38f411183490" src="https://github.com/user-attachments/assets/db135e13-dd39-4f31-838b-9ca9c16559c5" />


如对比图所示，传统 FFN 只有“升维（Up）+ 降维（Down）”两个线性层，而 SwiGLU 引入了并行的“门控（Gate）”分支，与“升维（Up）”分支做逐元素乘法后再进入“降维（Down）”层。

设输入归一化后的张量为 $X \in \mathbb{R}^{B \times S \times d_{\text{model}}}$，展平后 $M = B \cdot S$，<img width="136" height="30" alt="2f7e02f4-670e-4ef2-877f-4c571e5d39c4" src="https://github.com/user-attachments/assets/3bbbad93-3560-4cc7-9595-599c2d0a89e3" />，中间扩展维度为 $d_{\text{ff}}$：

### 1. 门控投影（Gate Projection，$W_{\text{gate}}$）

* **维度：** <img width="374" height="35" alt="076d159a-ed24-470d-9850-5d2e6d8bde90" src="https://github.com/user-attachments/assets/35c041f7-50c1-490e-b6d9-905a57ec63a8" />
* **计算：** $H_{\text{gate}} = X W_{\text{gate}}$，随后经激活函数（如 SiLU / Swish）得到门控权重 $\text{SiLU}(X W_{\text{gate}})$
* **参数量：** $d_{\text{model}} \cdot d_{\text{ff}}$
* **前向 GEMM FLOPs：** $2 B S \cdot d_{\text{model}} \cdot d_{\text{ff}}$

### 2. 升维投影（Up Projection，$W_{\text{up}}$）

* **维度：** $M = B \cdot S$，$K = d_{\text{model}}$，$N = d_{\text{ff}}$
* **计算：** $H_{\text{up}} = X W_{\text{up}}$，随后与门控分支做逐元素哈达玛积（Element-wise Product）：$H_{\text{mid}} = \text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})$
* **参数量：** $d_{\text{model}} \cdot d_{\text{ff}}$
* **前向 GEMM FLOPs：** $2 B S \cdot d_{\text{model}} \cdot d_{\text{ff}}$

*(注：工程上常把 $W_{\text{gate}}$ 与 $W_{\text{up}}$ 合并为单个矩阵乘 $X [W_{\text{gate}}, W_{\text{up}}]$，此时 $M = B \cdot S$，$K = d_{\text{model}}$，$N = 2 d_{\text{ff}}$。)*

### 3. 降维投影（Down Projection，$W_{\text{down}}$）

* **维度：** $M = B \cdot S$，$K = d_{\text{ff}}$，$N = d_{\text{model}}$
* **计算：** $Y_{\text{ffn}} = H_{\text{mid}} W_{\text{down}}$，输出形状还原为 $(B, S, d_{\text{model}})$
* **参数量：** $d_{\text{ff}} \cdot d_{\text{model}}$
* **前向 GEMM FLOPs：** $2 B S \cdot d_{\text{ff}} \cdot d_{\text{model}}$

### 为什么 SwiGLU 的 $d_{\text{ff}}$ 约为 $\frac{8}{3} d_{\text{model}}$？

传统两层 FFN（升维 $d_{\text{model}} \to 4 d_{\text{model}}$，降维 $4 d_{\text{model}} \to d_{\text{model}}$）的总参数量为 $8 d_{\text{model}}^2$。SwiGLU 有三个权重矩阵（Gate、Up、Down），总参数量为 $3 \cdot d_{\text{model}} \cdot d_{\text{ff}}$。令两者参数量相等：

$$3 \cdot d_{\text{model}} \cdot d_{\text{ff}} = 8 d_{\text{model}}^2 \implies d_{\text{ff}} = \frac{8}{3} d_{\text{model}} \approx 2.667 d_{\text{model}}$$

实际工程中通常会把 $\frac{8}{3} d_{\text{model}}$ 向上取整到特定倍数（如 128 或 256 的整数倍），以契合 Tensor Core 的 Tile 对齐与内存对齐要求。

---

## 四、 单层线性层总览与数值示例

把单层 Transformer Block 中的所有线性 GEMM 汇总如下（设 $T = B \cdot S$）：

| 线性层 | GEMM $(M, K, N)$ | 权重参数量 | 前向 GEMM FLOPs | 备注 |
| --- | --- | --- | --- | --- |
| **Q 投影** | $(T, d_{\text{model}}, n_h d_h)$ | $d_{\text{model}} n_h d_h$ | $2 T d_{\text{model}} n_h d_h$ | 可与 K、V 合并为单次 GEMM |
| **K 投影** | $(T, d_{\text{model}}, n_{kv} d_h)$ | $d_{\text{model}} n_{kv} d_h$ | $2 T d_{\text{model}} n_{kv} d_h$ | GQA 下 $n_{kv} < n_h$ |
| **V 投影** | $(T, d_{\text{model}}, n_{kv} d_h)$ | $d_{\text{model}} n_{kv} d_h$ | $2 T d_{\text{model}} n_{kv} d_h$ | GQA 下 $n_{kv} < n_h$ |
| **O 投影** | $(T, n_h d_h, d_{\text{model}})$ | $n_h d_h d_{\text{model}}$ | $2 T n_h d_h d_{\text{model}}$ | 拼接多头后映射回隐藏维 |
| **Gate 投影** | $(T, d_{\text{model}}, d_{\text{ff}})$ | $d_{\text{model}} d_{\text{ff}}$ | $2 T d_{\text{model}} d_{\text{ff}}$ | SwiGLU 门控分支；可与 Up 合并 |
| **Up 投影** | $(T, d_{\text{model}}, d_{\text{ff}})$ | $d_{\text{model}} d_{\text{ff}}$ | $2 T d_{\text{model}} d_{\text{ff}}$ | SwiGLU 升维分支 |
| **Down 投影** | $(T, d_{\text{ff}}, d_{\text{model}})$ | $d_{\text{ff}} d_{\text{model}}$ | $2 T d_{\text{ff}} d_{\text{model}}$ | 降维回隐藏维 |

### 代入具体数值算一遍

假设某单层配置为：$d_{\text{model}} = 4096$，$n_h = 32$，$n_{kv} = 8$（GQA 4:1），$d_h = 128$，$d_{\text{ff}} = 14336$，当前批次处理 $B = 2, S = 512 \Rightarrow M = 1024$：

1. **Q / K / V 投影：**
* Q：$(1024, 4096, 4096)$，参数 $16.78\text{M}$，FLOPs $\approx 34.36\text{ G}$
* K 与 V 各：$(1024, 4096, 1024)$，单层参数各 $4.19\text{M}$，FLOPs 各 $\approx 8.59\text{ G}$
* 合并 QKV 后单次 GEMM 形状为 $(1024, 4096, 6144)$。


2. **O 投影：**
* $(1024, 4096, 4096)$，参数 $16.78\text{M}$，FLOPs $\approx 34.36\text{ G}$。


3. **SwiGLU 三层：**
* Gate 与 Up 各：$(1024, 4096, 14336)$，单层参数各 $58.72\text{M}$，FLOPs 各 $\approx 120.26\text{ G}$
* Down：$(1024, 14336, 4096)$，参数 $58.72\text{M}$，FLOPs $\approx 120.26\text{ G}$
* 仅 FFN 三个线性层就占了单层约 $176.16\text{M}$ 参数和约 $360.78\text{ G}$ 前向 FLOPs，远超注意力线性层。



---

## 五、 硬件视角下的三个关键推论

* **张量并行（TP）切分点：** 对 $W_Q, W_K, W_V, W_{\text{gate}}, W_{\text{up}}$ 常按输出列维度（Column Parallel）**切分，各卡独立算出一部分输出，无需立即通信；对 $W_O, W_{\text{down}}$ 则常按**输入行维度（Row Parallel）切分，各卡算出部分和后通过 `AllReduce` 汇总。
* **MoE（混合专家）模型的 FFN 变化：** 若将单组稠密 FFN 替换为 $E$ 个专家、每个 Token 路由激活 Top-$k$ 个专家，则实际参与当前 Token 计算的 FFN 门控/升降维 FLOPs 会乘以激活专家数 $k$（而非总专家数 $E$），而权重显存则需按总专家数 $E$（或切分后的每卡专家数）存放。
* **非 GEMM 开销不可忽略：** 当 $M$ 很小时，注意力核心计算、RMSNorm、RoPE 与元素级乘加虽然 FLOPs 占比小，但内存读写次数多，在算子未融合时会显著拉低整体吞吐。
