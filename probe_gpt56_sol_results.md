# gpt-5.6-sol 上下文窗口实测（2026-11-28）

## 结论

| 指标 | 实测值 |
|---|---|
| 上游模型真实窗口 | **≈ 1,000,000 tokens** |
| 单次请求可接受输入上限 | **≈ 930k–960k tokens**（Kiro 预留约 5% 给输出） |
| 网关对外上报口径 | 200,000（`DEFAULT_MAX_INPUT_TOKENS` 回退值） |
| 与调用方式是否相关 | 否（4 种方式百分比完全一致） |

按 padding 字符数计，窗口为 **1,453,134 chars**；用 tiktoken 换算：
cl100k = 1,035,891 tokens，o200k = 986,000 tokens。真实规格应即 1M。

## 方法

Kiro 不暴露窗口大小，只在每轮结束后返回 `contextUsagePercentage`。网关把该原始值写入
`usage_ledger.jsonl`。用两个不同 padding 尺寸的百分比斜率求窗口，无需知道 tokenizer：

```
W_chars = (C2 - C1) / ((pct2 - pct1) / 100)
```

再对同一 padding 做 tiktoken 计数，得到 token 口径的估计。最后用递增 padding 实测 400 边界。

padding 为确定性伪随机可打印 ASCII（seed=20261128），约 0.68–0.71 tokens/char。

## 校准（4 种调用方式）

| 调用方式 | 40,000 chars | 100,000 chars | 窗口估计 (cl100k) | 窗口估计 (o200k) |
|---|---|---|---|---|
| OpenAI 非流式 | pct=2.882961 | pct=7.011968 | 1,035,891 | 986,000 |
| OpenAI 流式 | pct=2.882961 | pct=7.011968 | 1,035,891 | 986,000 |
| Anthropic 非流式 | pct=2.882961 | pct=7.011968 | 1,035,891 | 986,000 |
| Anthropic 流式 | pct=2.882961 | pct=7.011968 | 1,035,891 | 986,000 |

四种方式返回的 `contextUsagePercentage` 完全相同（1,453,134 chars 窗口）。

## 边界搜索（OpenAI 非流式）

| padding chars | pct | 结果 |
|---|---|---|
| 1,307,820 (90.0%) | 90.284386 | 200 接受（20.7s） |
| 1,351,414 (93.0%) | 93.287323 | 200 接受 |
| 1,373,211 (94.5%) | ~94.79%（推算） | **400 context_length_exceeded** |

- 实测接受上限：**1,351,414 chars**（≈ 918k o200k tokens / 963k cl100k tokens）
- 首次拒绝：**1,373,211 chars**
- 由百分比斜率推算，Kiro 在约 **94.8%** 处拒绝 → 约 **5.2%** 窗口留给输出。
- 若窗口 = 1,000,000，则可用输入上限 ≈ **947,873 tokens**。

网关口径下的观感：接受时 `prompt_tokens≈186,573`，拒绝点约 `≈189,600`（因为按 200k 缩放）。
这解释了为什么客户端把窗口设成 200k 时通常能在 ~190k 前安全压缩；设成 1M 时则会比真实上限高约 5%，
在 ~950k 附近撞 400。

## 根因：真实调用为什么看起来像 200k

不一致点不在 Kiro，而在网关的模型元数据回退：

1. `gpt-5.6-sol` 不在该账号 `/ListAvailableModels` 返回的 13 个模型里，
   `ModelResolver` 走 passthrough，`ModelInfoCache` 没有它的 `tokenLimits`。
2. `ModelInfoCache.get_max_input_tokens()` 因此返回
   `DEFAULT_MAX_INPUT_TOKENS = 200000`（`kiro/config.py:300`, `kiro/cache.py:129-142`）。
3. 网关用这个值把 Kiro 的 `contextUsagePercentage` 换算成客户端看到的 usage
   （`kiro/streaming_core.py:516-520`）：
   `prompt_tokens = pct × 200000 / 100`。
4. 于是真实上下文 ~90%–95%（~900k–950k tokens）时，客户端看到的
   `prompt_tokens` 只有 ~181k–190k。客户端按自身 1M 配置判断只用了 18%–19%，
   永远不会触发压缩，随后被 Kiro 的 400 打断。

运行时直接证据（`usage_ledger.jsonl`）：

| pct | gateway `input_tokens` | `context_window` | 真实 tokens（按 1M 窗口） |
|---|---|---|---|
| 90.284386 | 180,567 | 200000 | ≈ 903k |
| 93.287323 | 186,573 | 200000 | ≈ 933k |
| ~94.8（拒绝点） | ≈ 189,600 | 200000 | ≈ 948k |

真实调用记录：2026-11-28T11:23:29Z 的 gpt-5.6-sol 请求
`pct=90.661865, input_tokens=181,053`，5 秒后 OpenCode 报
`Model context limit reached` —— 客户端看到 181k，实际已到 ~906k。

## 注意

- 边界测试消耗了约 264 credits（两次大请求），测试结束后该 Kiro 账号返回
  `402 Monthly request limit exceeded`，未再继续探测。
- 重复实验：`.venv/bin/python probe_gpt56_sol.py --phase calibrate`
  边界：`--phase boundary --w-chars 1453134`（会产生大额 credit 消耗）。
