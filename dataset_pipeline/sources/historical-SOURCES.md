# Raw event-log sources

The files in this directory are the original XES event logs used to derive the event-log feature columns in `../alignment_complete_training_data.csv`. `MANIFEST.csv` records local checksums and confirms that each file's trace and event counts match the labelled training table.

| Dataset ID | Local file | Official source |
| --- | --- | --- |
| `bpi_2012` | `BPI_Challenge_2012.xes.gz` | [4TU BPI Challenge 2012](https://data.4tu.nl/articles/dataset/BPI_Challenge_2012/12689204) |
| `bpi_2015_municipality_1` | `BPIC15_1.xes` | [4TU BPI Challenge 2015](https://data.4tu.nl/articles/dataset/BPI_Challenge_2015/12685994) |
| `bpi_2015_municipality_2` | `BPIC15_2.xes` | [4TU BPI Challenge 2015](https://data.4tu.nl/articles/dataset/BPI_Challenge_2015/12685994) |
| `bpi_2015_municipality_4` | `BPIC15_4.xes` | [4TU BPI Challenge 2015](https://data.4tu.nl/articles/dataset/BPI_Challenge_2015/12685994) |
| `bpi_2015_municipality_5` | `BPIC15_5.xes` | [4TU BPI Challenge 2015](https://data.4tu.nl/articles/dataset/BPI_Challenge_2015/12685994) |
| `hospital_billing` | `Hospital_Billing_Event_Log.xes.gz` | [4TU Hospital Billing Event Log](https://data.4tu.nl/articles/dataset/Hospital_Billing_-_Event_Log/12705113) |
| `road_traffic_fines` | `Road_Traffic_Fine_Management_Process.xes.gz` | [4TU Road Traffic Fine Management Process](https://data.4tu.nl/articles/dataset/Road_Traffic_Fine_Management_Process/12683249) |
| `sepsis_cases` | `Sepsis_Cases_Event_Log.xes.gz` | [4TU Sepsis Cases Event Log](https://data.4tu.nl/articles/dataset/Sepsis_Cases_-_Event_Log/12707639) |

All sources are distributed under the 4TU General Terms of Use. Preserve the original attribution and comply with those terms when redistributing or using the logs.

The Hospital Billing file was retrieved from a public GitHub copy and its MD5 (`2784619352be170e01c0a65594539972`) matches the official 4TU file checksum. The Road Traffic official file service was temporarily unavailable; its public mirror is retained because its 150,370 traces and 561,470 events exactly match the training batch. Its compressed-byte MD5 differs from the official archive because the mirror was repackaged; use the official record above when a byte-identical archival copy is required.
