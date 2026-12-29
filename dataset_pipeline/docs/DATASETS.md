# 数据集来源、构建与复现说明

本文档记录论文中的数据集构建方法与当前仓库的可复现实验入口。

## 1. 文章中的完整数据集

文章构建的是 log–model pair 数据集，而不只是原始 XES 文件：

1. 读取九个原始事件日志，解析 XES，去掉空 trace，保证 case identifier 唯一。
2. 以完整 case 为单位无放回抽样；抽样比例为 10%, 20%, ..., 90%，随机种子为 101、202、303，因此每个日志生成 27 个 sublog。
3. 对每个 sublog 运行 55 个 process-discovery 配置：Inductive Miner 11 个、Heuristics Miner 31 个、ILP Miner 11 个、Alpha Miner 1 个、Split Miner 1 个。
4. 对 Petri net 做 dataset 内结构去重：使用包含 places、transition labels、arcs、initial/final markings 的 Weisfeiler–Lehman hash，每个 source dataset 保留每个 hash 的第一个模型。
5. 对发现模型计算 alignment fitness、alignment precision、token fitness、token precision；文章使用 600 秒的单指标超时，并保留四项指标都成功的 pair。
6. 为覆盖 fitness 和 precision 都低于 0.5 的区域，从已有模型生成扰动模型：transition relabeling 或 silent bypass insertion，扰动次数为 1–10，每级生成 300 个候选，最后保留 518 个符合条件的合成 pair。

文章报告的最终规模是 6,209 个 pair：5,691 个真实发现模型和 518 个合成扰动模型。

## 2. 当前仓库的实验边界

当前主入口是：

```bash
bash scripts/run_subset_only_candidates.sh
```

这个入口只做候选模型生成，不等同于文章中的完整数据集构建：

- 固定使用下表九个日志；
- 只生成 10%–90% 的 case-level sublog，完整日志不重新 discovery；
- 使用 3 个 seed 和 55 个配置，共 `9 × 27 × 55 = 13,365` 次 discovery attempt；
- 每次 discovery 默认最多 5 秒；timeout 是独立状态，不是分数 0；
- 不计算 fitness/precision，也不运行文章中的 synthetic augmentation；
- 结束后只把符合 `FULL_LOG_MAX_SECONDS=5` 的历史 full-log 模型合并进来，并按 dataset 做结构去重。

WABO 的 `receipt_phase_synthetic_time.xes` 是为了满足工具输入格式而加入的一秒递增 synthetic timestamp；它只保留活动顺序，不能用于 duration 或 time-based 结论。

## 3. 九个日志与下载来源

| dataset ID | 领域 | 推荐来源 | 本地路径 |
| --- | --- | --- | --- |
| `sepsis_cases` | healthcare | [4TU Sepsis Cases](https://data.4tu.nl/articles/dataset/Sepsis_Cases_-_Event_Log/12707639) | `datasets/Sepsis Cases - Event Log_1_all/Sepsis Cases - Event Log.xes` |
| `hospital_billing` | healthcare | [4TU Hospital Billing](https://data.4tu.nl/articles/dataset/Hospital_Billing_-_Event_Log/12705113) | `datasets/Hospital Billing - Event Log_1_all/Hospital Billing - Event Log.xes` |
| `road_traffic_fines` | public administration | [4TU Road Traffic Fine Management Process](https://data.4tu.nl/articles/dataset/Road_Traffic_Fine_Management_Process/12683249) | `datasets/Road Traffic Fine Management Process_1_all/Road_Traffic_Fine_Management_Process.xes` |
| `bpi_2013_open_problems` | IT service management | [4TU BPI Challenge 2013 Open Problems](https://data.4tu.nl/articles/dataset/BPI_Challenge_2013/12688556) | `datasets/expanded/bpi_2013_open_problems/BPI_Challenge_2013_open_problems.xes` |
| `bpi_2013_incidents` | IT service management | [4TU BPI Challenge 2013 Incidents](https://data.4tu.nl/articles/dataset/BPI_Challenge_2013/12693914) | `datasets/expanded/bpi_2013_incidents/BPI_Challenge_2013_incidents.xes` |
| `bpi_2020_request_for_payment` | travel expenses | [4TU BPI 2020 Request for Payment](https://data.4tu.nl/articles/dataset/BPI_Challenge_2020_Request_for_Payment/12706886) | `datasets/expanded/bpi_2020_request_for_payment/RequestForPayment.xes` |
| `helpdesk` | IT service management | [4TU Helpdesk](https://data.4tu.nl/articles/dataset/Dataset_belonging_to_the_help_desk_log_of_an_Italian_company/12675977) | `datasets/expanded/helpdesk/Helpdesk.xes` |
| `wabo_receipt_phase` | public administration | [4TU WABO Receipt Phase](https://data.4tu.nl/articles/dataset/Receipt_phase_of_an_environmental_permit_application_process/12709127) | `datasets/expanded/wabo_receipt_phase/receipt_phase_synthetic_time.xes` |
| `bpi_2020_prepaid_travel_cost` | travel expenses | [4TU BPI 2020 Prepaid Travel Costs](https://data.4tu.nl/articles/dataset/BPI_Challenge_2020_Prepaid_Travel_Costs/12696722) | `datasets/expanded/bpi_2020_prepaid_travel_cost/PrepaidTravelCost.xes` |

仓库中的 `datasets/expanded/SOURCES.md` 还记录了若干下载 URL 和 compressed-file SHA-256。复现时应优先使用上表的官方 4TU landing page，并在下载后核对 checksum；GitHub/GitLab mirror 只作为获取 cleaned XES 的便利来源，不能自动视为拥有再分发权。

## 4. 数据版权与仓库策略

结论：原始 XES 不应提交到 Git repository；仓库只保留下载说明、官方来源、引用信息、版本/校验和以及生成脚本即可。

具体规则：

- 每个数据集的 licence/access 条款以其官方 landing page 的当前记录为准，不要给整个九数据集列表笼统声明一个统一 licence。
- 4TU 数据页中的 attribution、citation、使用限制和 access 状态必须随复现记录保留。4TU 的 repository 条款说明，公开数据仍须遵守数据页 licence/Terms of Use；restricted 数据不能通过仓库代为重新发布。
- 不要把原始 `.xes`、`.xes.gz`、从它们直接抽取的 trace-level CSV、包含原始事件属性的压缩包或下载镜像提交到 repo。
- `.gitignore` 已忽略 `datasets/`；新贡献应继续保持这一策略。现有工作区中的数据和分析产物不要为了本说明文档删除，删除前需要单独审计其来源、用途和历史依赖。
- 派生的 PNML、汇总 CSV、特征表也应按“是否能重建原始数据或包含第三方受限内容”逐项审查；不能因为文件是派生物就自动认为可以公开。
- 如果未来要发布完整训练集，应优先发布 metadata/manifest 和可复现下载脚本；只有在逐个数据集确认再分发许可、隐私和第三方条款后，才能发布包含原始日志或其大规模派生物的归档包。

## 5. 建议的复现记录

每次运行至少记录：官方下载页面、实际下载 URL、下载日期、原始压缩文件 SHA-256、解压后 XES SHA-256、case/event 数量、是否使用 WABO synthetic timestamp，以及脚本和配置版本。当前候选实验的 operational parameters 还应记录 `DISCOVERY_TIMEOUT_SECONDS`、`CHECKPOINT_EVERY`、`FULL_LOG_MAX_SECONDS` 和 `OUTPUT_ROOT`。

该说明不替代法律意见；若某个数据页显示 restricted/embargo、EULA 或不明确的再分发条件，应停止复制该数据并联系数据集提供方。
