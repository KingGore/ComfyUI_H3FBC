"""ComfyUI_H3FBC

First Block Cache for the MiniMax H3 audio-video DiT.

节点：MiniMax H3 First Block Cache (model/patch/minimax)
"""

import logging
import sys
from pathlib import Path

logger = logging.getLogger("H3-FBC")

_here = Path(__file__).parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

try:
    from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    logger.info("[H3-FBC] 节点已加载: %s", list(NODE_CLASS_MAPPINGS))
except Exception as exc:  # 导入失败不能拖垮整个 ComfyUI 启动
    logger.error("[H3-FBC] 节点加载失败: %s", exc, exc_info=True)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
