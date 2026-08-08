"""ComfyUI 节点定义：MiniMax H3 First Block Cache。"""

import logging

from .fbc_patch import patch_minimax_h3_fbc

logger = logging.getLogger("H3-FBC")


class MiniMaxH3FirstBlockCache:
    """把 First Block Cache 挂到 MiniMax H3 DiT 上。

    接在 loader 之后、KSampler 之前，和 Sigma Shift / Sol-Attn 之类的
    model patch 节点可以串联（它们改 attention 和调度，FBC 改 block 循环，
    互不冲突）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "threshold": ("FLOAT", {
                    "default": 0.08, "min": 0.0, "max": 1.0, "step": 0.005,
                    "tooltip": "block0 残差的相对 L1 变化低于这个值就跳过其余 49 层。"
                               "越大越快、越容易掉细节。0.05 保守 / 0.08 均衡 / "
                               "0.12 激进；设 0 完全关闭跳过。",
                }),
                "warmup_steps": ("INT", {
                    "default": 3, "min": 0, "max": 100, "step": 1,
                    "tooltip": "前 N 步始终全量。早期步决定构图和运动，跳这些步"
                               "最容易毁画面。",
                }),
                "max_consecutive_skips": ("INT", {
                    "default": 4, "min": 0, "max": 100, "step": 1,
                    "tooltip": "最多连续跳过几步，之后强制来一次全量刷新缓存。"
                               "防止误差累积。0 = 不限制。",
                }),
                "dense_last_step": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "最后一步始终全量。末步直接决定输出清晰度，"
                               "开着基本没有速度损失。",
                }),
            },
            "optional": {
                "metric_stride": ("INT", {
                    "default": 1, "min": 1, "max": 64, "step": 1,
                    "tooltip": "比较残差时的抽行步长。1 = 精确。H3 的残差单份"
                               "可达数百 MB，显存紧张时设 4~8 能省下大部分缓存"
                               "占用，判定几乎不受影响。",
                }),
                "verbose": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "在控制台打印每步的命中情况和整段的命中率。"
                               "调 threshold 时建议先开。",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = ("MiniMax H3 First Block Cache：用第 0 层残差的步间变化预测"
                   "其余 49 层的变化，变化小就复用上一次的残差，命中一次省掉 "
                   "49/50 的 block 计算。")

    def apply(self, model, threshold, warmup_steps, max_consecutive_skips,
              dense_last_step, metric_stride=1, verbose=False):
        patched = patch_minimax_h3_fbc(
            model,
            threshold=threshold,
            warmup_steps=warmup_steps,
            max_consecutive_skips=max_consecutive_skips,
            dense_last_step=dense_last_step,
            metric_stride=metric_stride,
            verbose=verbose,
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3FirstBlockCache": MiniMaxH3FirstBlockCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3FirstBlockCache": "MiniMax H3 First Block Cache",
}
