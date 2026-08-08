# ComfyUI_H3FBC

**First Block Cache (FBC) for MiniMax H3** — 给 MiniMax H3 音视频 DiT 的推理加速节点。

用第 0 层 transformer block 的残差变化来预测其余 49 层的残差变化：变化小就复用上一步缓存的残差，直接跳过 block 1..49。命中一次，省掉 **49/50 的 block 计算**。

不改 ComfyUI 主仓任何代码，走官方 `patches_replace` 钩子接入。

---

## 目录

- [它解决什么问题](#它解决什么问题)
- [原理](#原理)
- [安装](#安装)
- [用法](#用法)
- [参数详解](#参数详解)
- [调参指南](#调参指南)
- [与其他加速节点组合](#与其他加速节点组合)
- [实现细节：H3 特有的三个坑](#实现细节h3-特有的三个坑)
- [显存占用](#显存占用)
- [已知局限（重要）](#已知局限重要)
- [验证边界](#验证边界)
- [自测](#自测)
- [常见问题](#常见问题)
- [License](#license)

---

## 它解决什么问题

MiniMax H3 的 DiT 有 **50 层** `DiTBlock`，每一步采样都要把 50 层全跑一遍。而扩散采样的相邻两步之间，hidden state 的变化往往很小 —— 尤其在采样中后段，模型其实在做微调而不是重构。这部分计算是可以省的。

First Block Cache 的思路来自一个经验观察：**第 0 层产生的残差，其步间变化幅度能很好地预测后面 49 层合起来产生的残差的步间变化幅度**。所以每步只要老老实实跑 block 0，拿它的残差和上一步比一下，就能低成本地判断「后面 49 层这次值不值得重算」。

---

## 原理

伪代码：

```python
orig = h.clone()                      # 必须事前 clone，见「三个坑」第 1 条
h    = block0(h)
first_residual = h - orig

if rel_l1(first_residual, prev_first_residual) < threshold:
    h = h + cached_rest_residual      # 命中：跳过 block 1..49
else:
    prev_first_residual = first_residual
    anchor = h.clone()
    for b in blocks[1:]:
        h = b(h)
    cached_rest_residual = h - anchor  # 未命中：全量跑，刷新缓存
```

判定指标是 **相对 L1 距离**：

```
rel_l1 = mean(|first_residual - prev_first_residual|) / mean(|prev_first_residual|)
```

以 fp32 累加计算，避免 bf16 下均值精度塌陷。

连续命中时 `prev_first_residual` **故意不更新**，始终保持与最近一次全量计算的基准比较。这样误差不会随连续跳过而逐步漂移。

### 接入方式

`comfy/ldm/minimax/model.py` 的 block 循环里本来就有官方钩子：

```python
patches_replace = transformer_options.get("patches_replace", {})
blocks_replace  = patches_replace.get("dit", {})
for i, block in enumerate(self.blocks):
    if ("double_block", i) in blocks_replace:
        h = blocks_replace[("double_block", i)](
            {"img": h, ...}, {"original_block": block_wrap})["img"]
    else:
        h = block(h, ...)
```

本插件对 `i = 0 .. num_layers-1` 全部注册 replace patch。block 0 的 patch 负责决策，block 1..49 的 patch 读决策标志：要跳就原样返回 `h`，不跳就调 `original_block`。最后一层的 patch 额外负责结算 `cached_rest_residual`。

**因此不需要修改 ComfyUI 主仓的任何文件。**

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/KingGore/ComfyUI_H3FBC.git
```

重启 ComfyUI。无额外 Python 依赖（只用 `torch`）。

### 要求

| 项 | 说明 |
|---|---|
| ComfyUI | 需要带 MiniMax H3 支持的版本（含 `comfy/ldm/minimax/model.py`）。开发时用的是 v0.30.0 |
| 模型 | MiniMax H3 DiT（t2va / i2va / fl2va / ref2va 均可） |
| PyTorch | 无特殊要求，开发时 2.11.0+cu130 |
| GPU | 无特殊要求（不含自定义 kernel，纯 PyTorch 张量运算） |

---

## 用法

节点名 **MiniMax H3 First Block Cache**，在节点菜单的 `model/patch/minimax` 分类下。

接在 **模型加载之后、KSampler 之前**：

```
Load Diffusion Model ──▶ MiniMax H3 First Block Cache ──▶ KSampler
                                                            ▲
                                          (latent / cond 等照常接)
```

和 ComfyUI 自带的 `MiniMax H3 Sigma Shift` 一样是标准 model patch 节点，串在 MODEL 链路上任意位置都行。

**第一次用建议开 `verbose`**，控制台会打印每步的命中情况和整段命中率，方便定阈值：

```
[H3-FBC] 已注入 | blocks=50 | threshold=0.080 | warmup=3 | max_skips=4 | dense_last=True | metric_stride=1
[H3-FBC] step 3 branch=(0,) 全量 (rel_l1=0.1032)
[H3-FBC] step 4 branch=(0,) 命中 (rel_l1=0.0614 < 0.0800, 连续 1)
[H3-FBC] step 5 branch=(0,) 命中 (rel_l1=0.0522 < 0.0800, 连续 2)
[H3-FBC] run 结束 branch=(0,): 11/20 步命中缓存 (55%)
```

---

## 参数详解

### threshold（默认 0.08）

核心参数。block 0 残差的相对 L1 变化低于这个值就跳过其余 49 层。

- **越大** → 命中越多 → 越快 → 越容易丢细节、糊掉高频纹理、动作变钝
- **越小** → 越保守 → 越接近原始画质
- **设 0** → 完全关闭跳过（此时输出与不挂本节点 **逐位一致**，可用来做 A/B 对照）

| 取值 | 定位 |
|---|---|
| 0.05 | 保守，画质优先 |
| 0.08 | 均衡（默认） |
| 0.12 | 激进，速度优先 |

### warmup_steps（默认 3）

前 N 步始终全量计算。

采样早期步决定构图、主体位置和运动轨迹，这几步跳过最容易毁画面 —— 而且早期步之间 hidden state 变化本来就大，跳了也不划算。保持 ≥2 有意义。

### max_consecutive_skips（默认 4）

最多连续跳过几步，之后强制来一次全量以刷新缓存。`0` = 不限制。

虽然 `prev_first_residual` 的基准锁定策略已经能抑制漂移，但 `cached_rest_residual` 本身会越用越旧。这个上限是第二道保险，防止长段连跳导致误差累积。

### dense_last_step（默认 True）

最后一步始终全量。末步直接决定输出的清晰度和锐度，而它只占总步数的 1/N，**开着基本不损失速度**。建议保持开启。

### metric_stride（可选，默认 1）

比较残差时的抽行步长。`1` = 用全部行精确比较。

H3 的残差张量单份可达数百 MB（见[显存占用](#显存占用)）。显存紧张时设 `4`~`8`，只保留抽样行做判定，能省下大部分缓存占用，而判定结果几乎不受影响（自测中 stride=8 与精确比较的命中步数一致）。

### verbose（可选，默认 False）

在控制台打印每步命中情况与整段命中率。调 `threshold` 时建议先开。

---

## 调参指南

推荐流程：

1. **建立基线**：`threshold=0`，记录一次生成的耗时和结果。此时输出与不挂节点逐位一致。
2. **开 verbose，从默认值起步**：`threshold=0.08`。看命中率和画质。
3. **按命中率调**：
   - 命中率 < 20% → 阈值太保守，加到 0.10~0.12
   - 命中率 > 70% 但画面发糊/动作发钝 → 阈值太激进，降到 0.05~0.06
4. **画质出问题时优先调这两个**，比动 `threshold` 更有针对性：
   - 构图/运动坏了 → 加 `warmup_steps`
   - 细节糊、纹理丢失 → 确认 `dense_last_step` 开着，并降低 `max_consecutive_skips`

**步数少的工作流要格外保守。** 用 4-step turbo LoRA（仓库里有 `minimax_h3_fl2v_lightx2v_turbo_4step`）时，每一步的信息量都极大，`warmup_steps=3` + `dense_last_step` 已经把 4 步全占满了，FBC 实际不会生效 —— 这是**正确**的保护行为。低步数场景本身就没有 FBC 的施展空间，想用就得把 `warmup_steps` 降到 1 并接受画质风险。FBC 的收益区间在 20 步以上的工作流。

---

## 与其他加速节点组合

FBC 钩的是 **block 循环层级**（`patches_replace`），和下面这些不冲突，可以叠加：

| 节点 | 钩的位置 | 与 FBC 关系 |
|---|---|---|
| Sol-Attn / FA3 等 attention 替换 | `optimized_attention_override` | 独立层级，**可叠加**。FBC 跳过的 block 里 attention 自然也不会被调用，两者收益乘性叠加 |
| MiniMax H3 Sigma Shift | `model_sampling` + transformer_options | 独立，可叠加 |
| LoRA | 权重 patch | 独立，可叠加 |

叠加时建议**先单独确认各自效果**再合起来用，否则出问题很难定位是谁的责任。

---

## 实现细节：H3 特有的三个坑

如果你想读代码或改这个插件，这三点是必须知道的。

### 1. `DiTBlock` 原地改写 hidden state

`comfy/ldm/minimax/model.py` 里的 `_mod_gate`：

```python
def _mod_gate(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
    return x
```

用的是 `addcmul_` —— **原地**累加残差并返回同一个张量。所以想拿到 block 0 的残差，**必须在调用 block 0 之前 clone 一份输入**，事后没法反推。这是本插件里那次 `h.clone()` 无法省掉的原因。

### 2. CFG 下 cond / uncond 必须分开缓存

H3 强制 `batch size 1`（`model.py` 里显式 `raise ValueError("MiniMax H3 supports batch size 1")`）。所以 CFG 时 cond 和 uncond 是**两次独立的 forward**，两条分支的 hidden state 完全不同。

缓存必须按 `transformer_options["cond_or_uncond"]` 分键存储。混用会直接出花屏 —— 这不是画质下降，是崩掉。

### 3. 节点输出被缓存复用，控制器会跨多次生成

ComfyUI 在节点输入不变时不会重新执行节点，所以 `FirstBlockCache` 实例会被复用，闭包里的状态跨多次生成一直留着。不重置的话，第二次生成会拿着上一次的残差乱跳。

本插件用 **sigma 单调性** 检测新 run：sigma 不再单调下降（或回到调度起点）就判定为新 run 并清空缓存。比自己维护步计数器稳，不受 cond/uncond 交错影响。

此外还处理了：序列长度变化（换分辨率/时长）时丢弃旧残差；clone 时 OOM 则降级为全量并作废缓存，避免拿着不同基准的残差混用。

---

## 显存占用

残差缓存的大小 = `seq_len × hidden_size × 2 bytes`（bf16）。H3 的 `hidden_size = 5376`。

以 5 秒 1088p t2va 为例，`seq_len ≈ 22356`：

```
单份残差 ≈ 22356 × 5376 × 2 B ≈ 240 MB
```

| 场景 | 每分支稳态 | 说明 |
|---|---|---|
| `metric_stride=1` | ≈ 480 MB | `prev_first` 240 MB + `cached_rest` 240 MB |
| `metric_stride=8` | ≈ 270 MB | `prev_first` 降到 ≈ 30 MB |

全量跑的那一步会有额外瞬时占用（输入 clone + 锚点 clone）。CFG 两条分支各自持有一套，所以总占用大致是上表的两倍。

代码里做了 buffer 复用（用 `torch.sub(h, orig, out=orig)` 就地把输入 clone 的显存改装残差），避免每步重复分配几百 MB。显存吃紧时优先调 `metric_stride`。

---

## 已知局限（重要）

### FBC 省算力，省不了权重搬运带宽

`comfy/model_prefetch.py` 的权重预取队列是在 block 循环里**逐块 pop** 的：

```python
for i, block in enumerate(self.blocks):
    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)   # ← 在这
    if ("double_block", i) in blocks_replace:                                 # ← 我们的 patch 在这
        ...
```

`prefetch_queue_pop` 的位置在本插件的 patch **之前**，而且是 lookahead-1 的流水线（跑第 i 块时预取第 i+1 块）。所以**被跳过的 block，权重照样会被搬到显存**。

这意味着：**如果 H3 推理的瓶颈在权重搬运而不是算力，实测加速会明显低于「跳过比例」暗示的理论值。**

预取只在 `patcher.is_dynamic()`（流式 / 部分驻留加载）时启用。判断你的情况：

- DiT 权重能完整驻留显存 → 预取不启用 → FBC 接近理论加速
- DiT 走流式加载 → 预取启用 → FBC 收益被搬运带宽吃掉一部分

参考：开发这个插件的机器是 RTX 5090（32 GB），DiT 是 `minimax_h3_ref2va_pruned_int8_convrot`（20 GB），几乎肯定走流式，所以这个局限在这台机器上是**会**触发的。

要彻底绕开，得整体包住 `MiniMaxH3Model._forward` 自己重写 block 循环，代价是复刻主仓代码、和 ComfyUI 版本强耦合。本插件**没有**这么做 —— 选择了零侵入换取版本兼容性。

### 理论加速上限

设命中率为 `p`，则省下的 block 计算约为 `p × 49/50`：

| 命中率 | 省下的 block 计算 |
|---|---|
| 30% | ≈ 29% |
| 50% | ≈ 49% |
| 70% | ≈ 69% |

实际墙钟加速还要打折：VAE 解码、text encoder、采样器开销都不受 FBC 影响，再叠加上面说的预取带宽问题。

---

## 验证边界

**已验证：**

- `test_fbc.py` 用假 block 栈复刻了 `model.py` 的真实循环结构（含 `addcmul_` 原地写法），20 项检查全部通过：
  - `threshold=0` 与不挂 patch **逐位一致**（`max|d| = 0`）
  - 正常阈值下有命中，输出接近参考解
  - `warmup_steps` / `dense_last_step` / `max_consecutive_skips` 三个约束都按预期生效
  - cond / uncond 缓存隔离，互不污染
  - 第二次采样 run 自动重置，两次结果一致
  - `metric_stride=8` 命中数与精确比较一致，且只存抽样行
  - bf16 路径（真实推理 dtype）正常
  - 序列长度变化不崩、不误用旧缓存
- `set_model_patch_replace` 的签名、patch key `("double_block", i)` 与主仓 `model.py` 读取端逐一对齐验证

**未验证：**

- **没有跑真实生成。** 实际加速比和画质影响需要你自己出片确认。
- 上面「已知局限」里预取带宽的实际影响程度是**推断**，没有实测数据支撑。

建议先开 `verbose` 跑一版，用日志里的命中率对照实际耗时，判断这个插件在你的配置下值不值得开。

---

## 自测

```bash
cd ComfyUI/custom_nodes/ComfyUI_H3FBC
python test_fbc.py
```

不需要 GPU，不需要真模型（用假 block 栈）。全绿输出 `全部通过`，有失败项会列出名字并以非 0 退出。

改动 `fbc_patch.py` 后建议跑一遍，尤其是那条 `threshold=0` 逐位一致的检查 —— 它能抓出绝大多数残差记账错误。

---

## 常见问题

**Q: 挂上以后完全没有命中，日志全是「全量」。**

先看步数够不够。`warmup_steps=3` + `dense_last_step=True` 在 4 步工作流里会把所有步占满，这是预期的保护行为。步数充足仍无命中就是阈值太保守，往上调。

**Q: 画面糊了 / 动作变钝了。**

降 `threshold`，或者加 `warmup_steps`，或者降 `max_consecutive_skips`。确认 `dense_last_step` 是开的。

**Q: 出花屏、彩色噪点。**

这不是阈值问题，是缓存串了。请提 issue 并附上工作流 + `verbose` 日志。先设 `threshold=0` 确认能回到正常输出（应该逐位一致）。

**Q: 提示「没能读到 diffusion_model.blocks」。**

节点接到了非 MiniMax H3 的模型上。本插件的残差记账依赖 H3 的 block 结构和 `patches_replace["dit"]` 钩子，其他模型不适用（此时节点会原样放行，不影响出图）。

**Q: OOM 了。**

调 `metric_stride` 到 4~8。代码里对 clone 失败有 OOM 兜底（降级为全量并作废缓存），不会崩，但会看到警告且 FBC 失效。

**Q: 能和 Sol-Attn / FA3 一起用吗？**

能，钩的层级不同，收益乘性叠加。见[与其他加速节点组合](#与其他加速节点组合)。

---

## License

MIT
