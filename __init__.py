"""ComfyUI_H3FBC

First Block Cache for the MiniMax H3 audio-video DiT.

节点：MiniMax H3 First Block Cache (model/patch/minimax)

--------------------------------------------------------------------------
必须用相对导入（`from .fbc_nodes import ...`）
--------------------------------------------------------------------------
ComfyUI 用 `spec_from_file_location(name, "<plugin>/__init__.py")` 把插件目录
当 package 加载，所以相对导入是可用的。

绝对导入在这里是**静默错误**：ComfyUI 根目录自己有一个 `nodes.py`，启动时早就
被导入并留在 `sys.modules["nodes"]` 里。插件里写 `from nodes import
NODE_CLASS_MAPPINGS` 会命中那个缓存，拿到 ComfyUI 的 450 个内置节点映射，
然后把它当成自己的导出交出去 —— **不抛异常、日志正常、但本插件的节点从未注册**，
表现就是「导入成功却搜不到节点」。

这也是本文件把节点定义放在 `fbc_nodes.py` 而不是惯用的 `nodes.py` 的原因：
彻底避开这个同名坑。
"""

import logging

logger = logging.getLogger("H3-FBC")

# 本插件真正应该导出的节点 ID，用于自检
_EXPECTED = {"MiniMaxH3FirstBlockCache"}

try:
    from .fbc_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    # 内容自检：光靠 try/except 抓不到「导入了错误模块」这种静默失败，
    # 所以这里必须校验拿到的映射确实是我们自己的。
    missing = _EXPECTED - set(NODE_CLASS_MAPPINGS)
    if missing:
        raise ImportError(
            "导入到的 NODE_CLASS_MAPPINGS 里缺少本插件节点 %s（实际 %d 条：%s）"
            % (sorted(missing), len(NODE_CLASS_MAPPINGS),
               sorted(NODE_CLASS_MAPPINGS)[:5])
        )
    if len(NODE_CLASS_MAPPINGS) != len(_EXPECTED):
        raise ImportError(
            "NODE_CLASS_MAPPINGS 条数异常（%d，预期 %d）：可能导入了别的模块"
            % (len(NODE_CLASS_MAPPINGS), len(_EXPECTED))
        )

    logger.info("[H3-FBC] 节点已注册: %s", sorted(NODE_CLASS_MAPPINGS))
except Exception as exc:
    # 导入失败不能拖垮整个 ComfyUI 启动，但要吼得足够响
    logger.error("[H3-FBC] 节点加载失败，本插件不会出现在节点列表里: %s",
                 exc, exc_info=True)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
