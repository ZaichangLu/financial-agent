# 论文与因子声明

## 离线导入

把核对过的定义保存为 UTF-8 JSON。一篇论文可包含多条声明，每条各自记录预测方向、来源和证据。下面用虚构数字演示字段，不能用作实证结论。

```json
{
  "title": "短期反转与交易量（格式示例）",
  "claims": [
    {
      "name": "五日反转",
      "formula": "returns(close, 5)",
      "direction": -1,
      "source": "示例稿 v1，第 3 页，式 (1)，表 2",
      "evidence": "过去五日累计涨幅越低，预计后续收益越高。",
      "target": {
        "metric": "ic",
        "value": 0.032,
        "tolerance": 0.005,
        "start": "2018-01-02",
        "end": "2023-12-29",
        "protocol_matched": false
      }
    },
    {
      "name": "相对成交量",
      "formula": "volume / mean(volume, 20)",
      "direction": 1,
      "source": "示例稿 v1，第 4 页，式 (2)",
      "evidence": "成交量相对于近二十日均量的比值越高，预期收益越高。",
      "target": null
    }
  ]
}
```

也可以在 Markdown 或 TXT 中嵌入一个或多个定义块。开头和结尾各自单独占一行。除下方形式，也支持使用 `[factor]` 和 `[/factor]` 包围 JSON。识别到显式定义块后，程序只读这些块，即使开启模型也不会发送这份文档。

````markdown
```factor
{
  "name": "五日反转",
  "formula": "returns(close, 5)",
  "direction": -1,
  "source": "示例稿 v1，第 3 页，式 (1)",
  "evidence": "过去五日累计涨幅越低，预计后续收益越高。"
}
```
````

**只将核准过的声明放入自动运行目录。** 本地 JSON、Markdown、TXT 显式定义视为用户编写，程序无法确认其中的引文或口径声明是否真实。保存待核工作时，可给对应声明添加 `"review": ["核对成交量单位"]`。缺失证据、位置、公式、名称或合法方向都会触发复核。缺失方向时占位值为 1，不能直接用于检验。

| 字段 | 核对要点 |
| --- | --- |
| `formula` | 价格和财务数据按当时可见时间对齐。引用行情 CSV 的小写列名，使用四则运算和下列算子。 |
| `direction` | 公式原值越高预期收益越高填 1，越低预期收益越高填 -1。若公式已带负号并完成定向，勿再次反转。 |
| `source`、`evidence` | 写明版本、页码、公式或表号，并给出能证明计算和方向的原文短摘。 |
| `target` | 无法确认论文中的单因子指标时填 null。日期范围含首尾，容差为事先确定的绝对差值。禁止用组合结果填单因子目标。 |
| `metric` | `ic` 为日均 Rank IC，`sharpe` 为年化夏普，`net_return` 为年化净收益率。收益率 8% 填 0.08。 |
| `protocol_matched` | 仅在人工确认样本区间、股票池、复权、分组、成交价、持有期、成本和指标定义均与[回测规则](backtest.md)一致后，才可设为布尔值 true。默认 false。 |

公式可用截面百分位排名 `rank(x)`、截面标准化 `zscore(x)`、`abs(x)`、自然对数 `log(x)`、滞后 `delay(x,n)`、差分 `delta(x,n)`、区间收益 `returns(x,n)`，以及含当日的滚动 `mean(x,n)`、`std(x,n)`、`sum(x,n)`、`min(x,n)`、`max(x,n)` 和 `corr(x,y,n)`。窗口填 1 至 4096 的整数，标准差与相关系数至少需要 2 个观测。参考 [Alpha 006](../examples/alpha006.json)。

## 可选模型抽取

未嵌入显式定义的 PDF、TXT、Markdown 可交给支持 Chat Completions 且支持 JSON 对象响应的模型。默认离线。显式开启后，程序会向配置的服务发送论文文字及符合字段名格式的列名，不附带文件路径、行情记录或历史结果。论文内容和列名可能敏感，请先确认有权发送。仅配置环境变量不会自动开启请求。

本地服务示例，端口和模型名按实际设置。

```sh
export FACTORLAB_LLM_BASE_URL='http://127.0.0.1:8000/v1'
export FACTORLAB_LLM_MODEL='your-model'
```

外部服务须使用 HTTPS 并设置 `FACTORLAB_LLM_API_KEY`。基础地址应截至 `/v1` 或服务指定的接口前缀，程序追加 `/chat/completions`。未指定地址时默认使用 `https://api.openai.com/v1`。也可统一用 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY`。地址和密钥使用同一套变量，避免将一个服务的密钥发给另一个服务。请通过环境注入密钥，切勿写进源码、论文或版本库。

```python
from pathlib import Path
from factorlab.papers import extract

draft = extract(Path("论文.pdf"), ["close", "volume"], use_llm=True)
print(draft["warnings"])
for claim in draft["claims"]:
    print(claim["source"], claim["formula"], claim["review"])
```

模型输出和 PDF 内嵌定义均须人工复核，程序不会采信其中的 `protocol_matched=true`。抽取器会检查模型引用的页码与引文能否对应，但无法判断语义是否正确或因子是否提取完整。对照原文核实后，按上方结构写入独立 JSON，补齐字段和预设容差，逐项解决 `review` 后重新运行。某项定义无法实现时保留复核原因。

## 读取范围

- 文本按 UTF-8 读取，单文件上限 4 MiB。PDF 上限 32 MiB，最多读取 300 页，提取文字达到 200 万字符后停止读取后续页。扫描件需先做 OCR，加密 PDF 需提供可读取版本。
- 每次模型请求最多使用 20,000 个正文字符，单篇最多 12 次请求。PDF 使用从 1 开始的物理页码。文本按每 20,000 字符划段。跨页、跨段公式及图片可能缺失，应检查 `warnings` 和原文。
- 无可读内容、模型调用失败或没有抽取到因子时进入待复核流程。此类状态不能作为因子无效的证据。

## 可选模型问答

仅在启动服务时传入 `--llm-chat` 才会调用模型问答。它与论文抽取分别开启，复用相同的服务配置。问答发送当前问题、应用提供的实验摘要和最近 12 条对话中的用户问题，每条历史消息最多 2,000 个字符。研究台和命令行的问题最多 1,500 个字符，请勿输入密钥或未经授权的研究内容。摘要与问题合计超过 64,000 个 JSON 字符时会提示缩小范围。

模型只能返回文本，没有工具或文件权限。问答不会批准待核因子、执行交易、改动实验或把推荐组合直接写入因子库。回答中的推断请用对应实验记录和原文核实。
