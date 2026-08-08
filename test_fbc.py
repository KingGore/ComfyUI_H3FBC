"""FBC 逻辑的数值自测。

用假 block 栈复刻 comfy/ldm/minimax/model.py 的 block 循环（含 in-place 残差
写法），不需要真模型/GPU。
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from fbc_patch import FirstBlockCache, _make_patch  # noqa: E402

S, D, NB = 256, 64, 12
torch.manual_seed(0)
WS = [torch.randn(D, D) * (0.3 / D ** 0.5) for _ in range(NB)]
GATES = [0.5 + 0.1 * i / NB for i in range(NB)]


class FakeBlock:
    """模仿 DiTBlock：原地累加残差并返回同一个张量。"""

    def __init__(self, i):
        self.i = i

    def __call__(self, h, t_emb, mod_segments, rope_freqs, transformer_options={}):
        w = WS[self.i].to(h.dtype)
        r = torch.tanh(h @ w) * (GATES[self.i] * t_emb.to(h.dtype))
        return h.addcmul_(r, torch.ones((), dtype=h.dtype))


BLOCKS = [FakeBlock(i) for i in range(NB)]


def run_loop(h, t_emb, transformer_options):
    """复刻 model.py:615-629 的循环。"""
    patches_replace = transformer_options.get("patches_replace", {})
    blocks_replace = patches_replace.get("dit", {})
    for i, block in enumerate(BLOCKS):
        if ("double_block", i) in blocks_replace:
            def block_wrap(args, _b=block):
                return {"img": _b(args["img"], args["t_emb"], args["mod_segments"],
                                  args["rope_freqs"],
                                  transformer_options=args["transformer_options"])}
            h = blocks_replace[("double_block", i)](
                {"img": h, "t_emb": t_emb, "mod_segments": None,
                 "rope_freqs": None, "transformer_options": transformer_options},
                {"original_block": block_wrap})["img"]
        else:
            h = block(h, t_emb, None, None, transformer_options=transformer_options)
    return h


def make_to(sigmas, sigma, cond_or_uncond, fbc=None):
    to = {"sigmas": torch.tensor([sigma]),
          "sample_sigmas": torch.tensor(sigmas),
          "cond_or_uncond": list(cond_or_uncond)}
    if fbc is not None:
        to["patches_replace"] = {
            "dit": {("double_block", i): _make_patch(fbc, i, NB) for i in range(NB)}
        }
    return to


def sample(sigmas, fbc=None, branches=((0,),), dtype=torch.float32, seed=1):
    """跑完整调度，返回每条分支最后一步的输出。"""
    outs = {}
    for br in branches:
        torch.manual_seed(seed)
        h = torch.randn(S, D, dtype=dtype)
        for k in range(len(sigmas) - 1):
            sig = sigmas[k]
            to = make_to(sigmas, sig, br, fbc)
            # t_emb 必须步间平滑变化，否则 rel_l1 全程远超阈值、FBC 无命中空间。
            # 真实 DiT 里相邻步的 block0 残差变化通常在个位数百分比量级，这里用
            # 0.5 + 0.5*(1-sigma) 复现这个尺度（步间相对变化 ~2.5%-5%）。
            t_emb = torch.tensor(0.5 + 0.5 * (1.0 - sig), dtype=dtype)
            h = run_loop(h, t_emb, to)
        outs[br] = h
    return outs


def rel_err(a, b):
    return float((a - b).abs().mean() / b.abs().mean())


SIGMAS = [1.0 - i / 20 for i in range(20)] + [0.0]
FAILED = []


def check(name, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + name + (" | " + detail if detail else ""))
    if not cond:
        FAILED.append(name)


print("torch", torch.__version__)
print("\n[1] threshold=0 必须与不打 patch 逐位一致")
ref = sample(SIGMAS)[(0,)]
fbc0 = FirstBlockCache(threshold=0.0)
got = sample(SIGMAS, fbc0)[(0,)]
check("threshold=0 bitwise 相同", torch.equal(ref, got),
      "max|d|=%.3e" % float((ref - got).abs().max()))
st0 = fbc0._states[(0,)]
check("threshold=0 零命中", st0.n_skipped == 0,
      "%d/%d" % (st0.n_skipped, st0.n_calls))

print("\n[2] 正常阈值：有命中且输出接近")
fbc = FirstBlockCache(threshold=0.08, warmup_steps=3, max_consecutive_skips=4,
                      dense_last_step=True, verbose=False)
got = sample(SIGMAS, fbc)[(0,)]
st = fbc._states[(0,)]
err = rel_err(got, ref)
check("有命中", st.n_skipped > 0, "%d/%d 步命中" % (st.n_skipped, st.n_calls))
check("输出接近参考", err < 0.05, "rel_err=%.4f" % err)

print("\n[3] warmup / dense_last / streak 约束生效")
fbcW = FirstBlockCache(threshold=1e9, warmup_steps=3, max_consecutive_skips=0,
                       dense_last_step=True)
sample(SIGMAS, fbcW)
stW = fbcW._states[(0,)]
n_steps = len(SIGMAS) - 1
# 阈值无穷大 => warmup 的 step 0/1/2 走全量（同时把 prev_first + cached_rest
# 都填好），step 3..18 全部命中，step 19 因 dense_last_step 走全量。
check("warmup+末步未被跳过", stW.n_skipped == n_steps - 3 - 1,
      "skipped=%d / steps=%d (期望 %d)" % (stW.n_skipped, n_steps, n_steps - 4))

fbcS = FirstBlockCache(threshold=1e9, warmup_steps=0, max_consecutive_skips=2,
                       dense_last_step=False)
sample(SIGMAS, fbcS)
stS = fbcS._states[(0,)]
check("streak 上限生效", stS.n_skipped <= n_steps * 2 / 3 + 1,
      "skipped=%d / steps=%d (上限 2 连跳)" % (stS.n_skipped, n_steps))

print("\n[4] cond/uncond 缓存隔离")
fbcC = FirstBlockCache(threshold=0.08, warmup_steps=3)
outs = sample(SIGMAS, fbcC, branches=((0,), (1,)))
refs = sample(SIGMAS, None, branches=((0,), (1,)))
check("两分支各自建了 state", set(fbcC._states) == {(0,), (1,)},
      str(sorted(fbcC._states)))
# 同 seed 同调度，两分支参考解相同；关键是 FBC 下也不能互相污染
e0 = rel_err(outs[(0,)], refs[(0,)])
e1 = rel_err(outs[(1,)], refs[(1,)])
check("cond 分支输出正常", e0 < 0.05, "rel_err=%.4f" % e0)
check("uncond 分支输出正常", e1 < 0.05, "rel_err=%.4f" % e1)

print("\n[5] 第二次采样 run 自动重置")
fbcR = FirstBlockCache(threshold=0.08, warmup_steps=3)
o1 = sample(SIGMAS, fbcR)[(0,)]
calls1 = fbcR._states[(0,)].n_calls
o2 = sample(SIGMAS, fbcR)[(0,)]   # 复用同一个控制器，模拟节点输出被缓存
calls2 = fbcR._states[(0,)].n_calls
check("run 内计数归零", calls1 == calls2 == n_steps,
      "run1=%d run2=%d" % (calls1, calls2))
check("两次 run 结果一致", torch.equal(o1, o2),
      "max|d|=%.3e" % float((o1 - o2).abs().max()))

print("\n[6] metric_stride 省显存但判定不跑偏")
fbcM = FirstBlockCache(threshold=0.08, warmup_steps=3, metric_stride=8)
gotM = sample(SIGMAS, fbcM)[(0,)]
stM = fbcM._states[(0,)]
errM = rel_err(gotM, ref)
check("stride=8 仍有命中", stM.n_skipped > 0,
      "%d/%d" % (stM.n_skipped, st.n_calls))
check("stride=8 命中数与精确接近", abs(stM.n_skipped - st.n_skipped) <= 2,
      "stride8=%d vs exact=%d" % (stM.n_skipped, st.n_skipped))
check("stride=8 输出接近参考", errM < 0.05, "rel_err=%.4f" % errM)
check("prev_first 只存抽样行", stM.prev_first is None or stM.prev_first.shape[0] == (S + 7) // 8,
      str(None if stM.prev_first is None else tuple(stM.prev_first.shape)))

print("\n[7] bf16 路径（真实推理 dtype）")
refB = sample(SIGMAS, None, dtype=torch.bfloat16)[(0,)]
fbcB = FirstBlockCache(threshold=0.08, warmup_steps=3)
gotB = sample(SIGMAS, fbcB, dtype=torch.bfloat16)[(0,)]
errB = rel_err(gotB.float(), refB.float())
check("bf16 有命中", fbcB._states[(0,)].n_skipped > 0,
      "%d/%d" % (fbcB._states[(0,)].n_skipped, fbcB._states[(0,)].n_calls))
check("bf16 输出接近参考", errB < 0.06, "rel_err=%.4f" % errB)

print("\n[8] 序列长度变化不会用错缓存")
fbcL = FirstBlockCache(threshold=0.08, warmup_steps=0)
torch.manual_seed(1)
h = torch.randn(S, D)
for k in range(4):
    h = run_loop(h, torch.tensor(1.0 - SIGMAS[k]), make_to(SIGMAS, SIGMAS[k], (0,), fbcL))
# 换分辨率：同一控制器碰到不同 seq_len
h2 = torch.randn(S * 2, D)
ok = True
try:
    for k in range(4, 8):
        h2 = run_loop(h2, torch.tensor(1.0 - SIGMAS[k]),
                      make_to(SIGMAS, SIGMAS[k], (0,), fbcL))
except Exception as exc:
    ok = False
    print("    异常:", type(exc).__name__, exc)
check("seq_len 变化不崩", ok and h2.shape[0] == S * 2)
check("torch.cuda.OutOfMemoryError 可引用", hasattr(torch.cuda, "OutOfMemoryError"))

print("\n" + ("全部通过" if not FAILED else "失败项: " + ", ".join(FAILED)))
sys.exit(1 if FAILED else 0)
