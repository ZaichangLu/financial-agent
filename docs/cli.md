# 命令行使用指南

在项目根目录、安装好依赖的 Python 环境里运行。可以随时用 `python -m factorlab --help` 或 `python -m factorlab run --help` 查看选项。

## 先试一遍

```sh
python -m factorlab demo
python -m factorlab chat --demo --ask "噪声对照为什么没通过？"
python -m factorlab chat --demo --ask "候选组合的前向验证结果如何？"
python -m factorlab report --demo --out reports/demo.json
python -m factorlab demo --serve
```

最后一条命令启动模拟工作台。在浏览器访问 [本机工作台](http://127.0.0.1:8765)，在终端按 Ctrl+C 停止。端口已占用时加 `--port 8766` 并在浏览器中使用相同端口。

首次执行 `demo` 会用 420 个交易日的模拟行情检验四条记录，随后使用扩展至 500 日的行情验证冻结组合。再次执行直接读取已有的模拟批次。模拟样本含人为植入的信号，仅用于检查流程。

默认工作目录是当前目录下的 `.factorlab`，其中 `demo` 和 `research` 分别保存模拟实验与真实研究。每个空间包含数据库、对话及按内容保存的论文和行情快照。请妥善保管整个工作目录，不要公开提交。不同市场、股票池或项目可指定独立目录，`--root` 写在子命令前。

```sh
python -m factorlab --root ./study-a serve
python -m factorlab --root ./study-a report
```

## 研究自己的论文

备好[论文与声明](papers.md)、[行情 CSV](formula.md)。下列示例中的路径替换为实际文件位置。

```sh
python -m factorlab run --papers ./papers --data ./market.csv
python -m factorlab chat --ask "本批次概览"
python -m factorlab chat
python -m factorlab serve
```

- `run` 接受单个文件或目录。目录模式递归扫描 PDF、TXT、MD、JSON，跳过隐藏项、符号链接、指定的配置文件和扫描途中遇到的当前实验空间。请把论文与报告、其他笔记放在不同目录。
- 每次运行生成新批次，已有声明保留并用本批次行情复算。已导入的相同内容按文件哈希去重。若首次离线导入未抽取出公式，显式开启模型并再次导入同一文件，可以重试尚未人工修订的待提取条目。可在工作台核准或补填定义，或将核对好的 JSON 作为新来源导入。
- `chat` 读取最新批次，支持按因子名或 ID 提问。输入「退出」、`quit`、`exit` 或按 Ctrl+D 结束。对话只读。
- `serve` 打开真实研究空间，支持导入、复核与查询。演示服务使用单独的 `demo --serve`。

如要调整门槛，可在运行前准备 UTF-8 JSON 文件，例如 `rules.json`。

```json
{
  "cost_bps": 5,
  "min_assets": 10,
  "min_days": 30,
  "min_ic": 0.02,
  "alpha": 0.05
}
```

```sh
python -m factorlab run --papers ./papers/one.json --data market.csv --config rules.json
```

传入配置时，未列出的字段采用[验证默认值](backtest.md)。省略 `--config` 时沿用上批次的请求参数。报告的 `requested` 与 `config` 分别记载请求参数和实际参数，后者的多重检验次数可能根据已有尝试上调。

## 导出批次和前向验证

```sh
python -m factorlab report
python -m factorlab report --batch 1 --out reports/batch-1.json
python -m factorlab verify --batch 1 --data market-extended.csv
python -m factorlab report --batch 1 --out reports/batch-1-verified.json
```

`report` 默认向终端输出最新批次的完整 JSON。指定 `--out` 时创建新文件，已有文件不会被覆盖。每条记录的 `status` 为入库 `accepted`、未通过 `rejected` 或待复核 `pending`，`reproduction` 单独说明原文对照结果。

`verify` 仅用于存在冻结组合的批次。传入完整历史和追加日期合并后的 CSV，保留原字段、原证券和所有历史观测。新日期至少需要 `min_days + 2` 个交易日，默认 32 日。每批次只保存一次前向验证结果，可在 `proposal.forward` 中查看组合、基准及二者差异。请先检查新数据的完整性。

## 按需启用模型

默认使用本地解析和规则问答。设置好[模型连接参数](papers.md)后，可分别显式启用下列功能。

| 命令选项 | 效果 |
| --- | --- |
| `run --llm` | 允许发送待抽取的论文正文和字段名 |
| `chat --llm-chat` | 允许发送当前问题、近期用户问题和实验摘要 |
| `serve --llm` | 允许在上传时勾选模型抽取 |
| `serve --llm-chat` | 为网页对话启用模型问答 |

两种功能独立控制。开启前请确认论文及研究信息可以发送到配置的服务。模型抽取结果需要人工核准。
