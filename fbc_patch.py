"""First Block Cache (FBC) for the MiniMax H3 audio-video DiT.

原理
----
H3 的 50 层 DiTBlock 是残差堆叠。FBC 的观察是：**第 0 层产生的残差**
(block0(h) - h) 在相邻两个采样步之间的变化幅度，能很好地预测**后面 49 层
合起来产生的残差**的变化幅度。所以：

    orig = h.clone()
    h    = block0(h)
    first_residual = h - orig

    if rel_l1(first_residual, prev_first_residual) < threshold:
        h = h + cached_rest_residual      # 跳过 block 1..49
    else:
        prev_first_residual = first_residual
        anchor = h.clone()
        for b in blocks[1:]:  h = b(h)
        cached_rest_residual = h - anchor

命中一次就省掉 49/50 的 block 计算。

接入方式
--------
`comfy/ldm/minimax/model.py` 的 block 循环里已经有官方钩子：

    patches_replace = transformer_options.get("patches_replace", {})
    blocks_replace  = patches_replace.get("dit", {})
    if ("double_block", i) in blocks_replace: ...

所以我们对 i = 0..num_layers-1 全部注册 replace patch，**不需要改主仓任何代码**。

两个 H3 特有的坑
----------------
1. `DiTBlock.forward` 里的 `_mod_gate` 用的是 `x[a:b].addcmul_(...)`，
   **原地改写** h。所以想拿到 block0 的残差，必须在调用 block0 **之前**
   clone 一份输入，不能事后反推。
2. CFG 时 cond / uncond 是两次独立 forward（H3 强制 batch=1），两条分支的
   hidden state 完全不同，缓存必须按 `transformer_options["cond_or_uncond"]`
   分开存，否则互相污染直接出花屏。

已知局限
--------
`comfy.model_prefetch` 的权重预取队列是在 block 循环里逐块 pop 的，位置在我们
的 patch 之前。所以被跳过的 block **权重照样会被搬到显存**。FBC 省的是算力，
省不了权重搬运带宽。如果这台机器上 H3 是 CPU offload / 流式加载在跑，实测加速
会明显低于「跳过比例」暗示的理论值。
"""

import logging

import torch

logger = logging.getLogger("H3-FBC")

# transformer_options 里存本步决策的键，供同一 forward 内的后续 block 读取
_SKIP_FLAG = "_h3fbc_skip_rest"


def _branch_key(transformer_options):
    """cond / uncond 分支标识。H3 batch=1，所以每次 forward 只有一条分支。"""
    cu = transformer_options.get("cond_or_uncond", None)
    if not cu:
        return ("na",)
    return tuple(int(v) for v in cu)


def _current_sigma(transformer_options):
    s = transformer_options.get("sigmas", None)
    if s is None:
        return None
    try:
        return float(s.flatten()[0])
    except Exception:
        return None


def _step_index(sigma, transformer_options):
    """把当前 sigma 定位到完整调度里的步号 -> (step_idx, total_steps)。

    sample_sigmas 长度 = 步数 + 1（末尾补 0），采样 loop 跑 total 步。
    找最接近的一项即可，比自己维护计数器稳（不受 cond/uncond 交错影响）。
    """
    ss = transformer_options.get("sample_sigmas", None)
    if ss is None or sigma is None:
        return -1, 0
    try:
        vals = [float(v) for v in ss.flatten()]
    except Exception:
        return -1, 0
    total = len(vals) - 1
    if total < 1:
        return -1, 0
    best_i, best_d = -1, None
    for i in range(total):
        d = abs(vals[i] - sigma)
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return best_i, total


def _is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


class _BranchState:
    """一条分支（cond 或 uncond）在一次采样 run 内的缓存。"""

    __slots__ = ("prev_first", "cached_rest", "anchor", "skip", "streak",
                 "seq_len", "last_sigma", "n_calls", "n_skipped", "disabled")

    def __init__(self):
        self.reset()
        self.disabled = False

    def reset(self):
        self.prev_first = None      # 上一步 block0 的残差（可能是抽样行）
        self.cached_rest = None     # 上一次全量跑出来的 block1..N-1 残差
        self.anchor = None          # 本次全量跑的起点快照
        self.skip = False
        self.streak = 0
        self.seq_len = None
        self.last_sigma = None
        self.n_calls = 0
        self.n_skipped = 0

    def free(self):
        self.prev_first = None
        self.cached_rest = None
        self.anchor = None


class FirstBlockCache:
    """FBC 控制器。一个实例服务一次节点 patch（可跨多次采样 run，自动重置）。"""

    def __init__(self, threshold=0.08, warmup_steps=3, max_consecutive_skips=4,
                 dense_last_step=True, metric_stride=1, verbose=False):
        self.threshold = float(threshold)
        self.warmup_steps = int(warmup_steps)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.dense_last_step = bool(dense_last_step)
        self.metric_stride = max(1, int(metric_stride))
        self.verbose = bool(verbose)
        self._states = {}

    # ---------------------------------------------------------------- helpers
    def _state(self, key):
        st = self._states.get(key)
        if st is None:
            st = _BranchState()
            self._states[key] = st
        return st

    def _metric_view(self, residual):
        """用于比较的张量。stride>1 时抽行，省显存（残差全长可达数百 MB）。"""
        if self.metric_stride == 1:
            return residual
        return residual[:: self.metric_stride].clone()

    @staticmethod
    def _rel_l1(cur, prev):
        """相对 L1 距离，fp32 累加避免 bf16 精度塌陷。"""
        prev_mag = prev.abs().mean(dtype=torch.float32)
        if not torch.isfinite(prev_mag) or prev_mag <= 0:
            return None
        diff = (cur.to(torch.float32) - prev.to(torch.float32)).abs().mean()
        return float(diff / prev_mag)

    def _flush_run_stats(self, key, st):
        if self.verbose and st.n_calls > 0:
            pct = 100.0 * st.n_skipped / st.n_calls
            logger.info(
                "[H3-FBC] run 结束 branch=%s: %d/%d 步命中缓存 (%.0f%%)",
                key, st.n_skipped, st.n_calls, pct,
            )

    # ------------------------------------------------------------- block 0
    def first_block(self, h, block_args, original_block):
        to = block_args["transformer_options"]
        key = _branch_key(to)
        st = self._state(key)

        sigma = _current_sigma(to)
        step_idx, total_steps = _step_index(sigma, to)

        # 新 run 检测：sigma 不再单调下降，或回到了调度起点。
        # 节点输出会被 ComfyUI 缓存复用，同一个控制器实例会跨多次生成，
        # 不重置的话第二次生成会拿着上一次的残差乱跳。
        new_run = (
            st.last_sigma is None
            or (sigma is not None and sigma >= st.last_sigma - 1e-9)
            or step_idx == 0
        )
        if new_run and st.n_calls > 0:
            self._flush_run_stats(key, st)
        if new_run:
            st.reset()
        st.last_sigma = sigma

        # 序列长度变了（换分辨率/时长）→ 旧残差不可用
        if st.seq_len is not None and st.seq_len != h.shape[0]:
            st.free()
            st.prev_first = None
            st.cached_rest = None
        st.seq_len = h.shape[0]

        st.n_calls += 1
        st.skip = False
        to[_SKIP_FLAG] = False

        if st.disabled:
            return original_block(block_args)["img"]

        # ---- 本步是否允许跳过 ----
        in_warmup = step_idx >= 0 and step_idx < self.warmup_steps
        is_last = self.dense_last_step and total_steps > 0 and step_idx == total_steps - 1
        streak_capped = (
            self.max_consecutive_skips > 0 and st.streak >= self.max_consecutive_skips
        )
        may_skip = (
            self.threshold > 0.0
            and not in_warmup
            and not is_last
            and not streak_capped
            and st.prev_first is not None
            and st.cached_rest is not None
            and st.cached_rest.shape[0] == h.shape[0]
        )

        try:
            orig = h.clone()
        except Exception as exc:
            if not _is_oom(exc):
                raise
            logger.warning("[H3-FBC] clone 输入时显存不足，本次生成关闭 FBC")
            st.disabled = True
            st.free()
            return original_block(block_args)["img"]

        h = original_block(block_args)["img"]
        # 复用 orig 的显存装残差：H3 的 h 是 [seq_len, 5376]，5s@1088p 下单份
        # 就有几百 MB，每步多分配一次很容易把 5090 顶到 OOM。
        first_residual = torch.sub(h, orig, out=orig)

        rel = None
        if may_skip:
            cur_metric = self._metric_view(first_residual)
            if cur_metric.shape == st.prev_first.shape:
                rel = self._rel_l1(cur_metric, st.prev_first)
            del cur_metric

        if rel is not None and rel < self.threshold:
            # 命中：直接补上缓存的 block1..N-1 残差，后面的 block 全部跳过。
            # 原地加：h 是本次 forward 自己 torch.empty 出来的 buffer，block 内部
            # 也一直在原地改它，没有外部别名，可以安全复用。
            h.add_(st.cached_rest.to(dtype=h.dtype, device=h.device))
            st.skip = True
            st.streak += 1
            st.n_skipped += 1
            to[_SKIP_FLAG] = True
            if self.verbose:
                logger.info(
                    "[H3-FBC] step %d branch=%s 命中 (rel_l1=%.4f < %.4f, 连续 %d)",
                    step_idx, key, rel, self.threshold, st.streak,
                )
            # prev_first 故意不更新：保持与最近一次全量计算的基准比较，
            # 避免连续跳过时基准逐步漂移、误差累积。
            del first_residual
            return h

        # 未命中：走全量，更新基准并记录锚点
        st.streak = 0
        st.prev_first = self._metric_view(first_residual)
        del first_residual
        try:
            st.anchor = h.clone()
        except Exception as exc:
            if not _is_oom(exc):
                raise
            logger.warning("[H3-FBC] clone 锚点时显存不足，本步不更新缓存")
            st.anchor = None
            # 同时作废旧残差：否则 prev_first 是本步的、cached_rest 是更早某步的，
            # 两个基准错位，后续命中会补上一个不匹配的残差。
            st.cached_rest = None
        if self.verbose:
            logger.info(
                "[H3-FBC] step %d branch=%s 全量%s",
                step_idx, key,
                "" if rel is None else " (rel_l1=%.4f)" % rel,
            )
        return h

    # -------------------------------------------------------- blocks 1..N-1
    def mid_block(self, h, block_args, original_block, is_last_block):
        to = block_args["transformer_options"]
        if to.get(_SKIP_FLAG, False):
            return h  # 已经由 block0 补过残差

        h = original_block(block_args)["img"]

        if is_last_block:
            st = self._state(_branch_key(to))
            if st.anchor is not None:
                try:
                    # 复用 anchor 的显存装残差，避免再分配一份全长张量
                    st.cached_rest = torch.sub(h, st.anchor, out=st.anchor)
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    logger.warning("[H3-FBC] 计算残差时显存不足，缓存作废")
                    st.cached_rest = None
                st.anchor = None
        return h


def _make_patch(fbc, index, num_blocks):
    is_first = index == 0
    is_last = index == num_blocks - 1

    def patch(args, extra):
        original_block = extra["original_block"]
        h = args["img"]
        if is_first:
            return {"img": fbc.first_block(h, args, original_block)}
        return {"img": fbc.mid_block(h, args, original_block, is_last)}

    return patch


def _num_blocks(model):
    try:
        blocks = model.get_model_object("diffusion_model.blocks")
        return len(blocks)
    except Exception:
        pass
    try:
        return len(model.model.diffusion_model.blocks)
    except Exception:
        return 0


def patch_minimax_h3_fbc(model, threshold=0.08, warmup_steps=3,
                         max_consecutive_skips=4, dense_last_step=True,
                         metric_stride=1, verbose=False):
    """给 ComfyUI MODEL 注入 First Block Cache，返回 clone，不动原对象。"""
    patched = model.clone()
    n = _num_blocks(model)
    if n < 2:
        logger.warning(
            "[H3-FBC] 没能读到 diffusion_model.blocks（拿到 %d 层），"
            "这个模型可能不是 MiniMax H3，FBC 未生效", n
        )
        return patched

    fbc = FirstBlockCache(
        threshold=threshold,
        warmup_steps=warmup_steps,
        max_consecutive_skips=max_consecutive_skips,
        dense_last_step=dense_last_step,
        metric_stride=metric_stride,
        verbose=verbose,
    )
    for i in range(n):
        patched.set_model_patch_replace(_make_patch(fbc, i, n), "dit", "double_block", i)

    logger.info(
        "[H3-FBC] 已注入 | blocks=%d | threshold=%.3f | warmup=%d | "
        "max_skips=%d | dense_last=%s | metric_stride=%d",
        n, threshold, warmup_steps, max_consecutive_skips,
        dense_last_step, metric_stride,
    )
    return patched
