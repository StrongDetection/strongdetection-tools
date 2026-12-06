# Logging

```python
from strongdetection_tools import get_logger

log = get_logger(__name__, fmt="json", fields={"run_id": "r1", "worker": 2})
log.info("tile done", extra={"tile": "KIDS_0.0_-28.2", "objects": 512})
```

```json
{"time": "2026-01-01T12:00:00.000+00:00", "level": "INFO", "logger": "worker", "message": "tile done", "pod": "worker-abc", "run_id": "r1", "worker": 2, "tile": "KIDS_0.0_-28.2", "objects": 512}
```

## Settings

| argument | environment | default |
|---|---|---|
| `level` | `LOG_LEVEL` | `INFO` |
| `fmt` | `LOG_FORMAT` | `text` |
| `loki_url` | `LOKI_URL` | off |
| `fields` | | none |

An argument wins over the environment. So a pipeline can switch a whole run to
JSON by setting `LOG_FORMAT=json` on its steps, without code changes.

## Formats

| `fmt` | output | `fields` and `extra=` |
|---|---|---|
| `text` | `time \| level \| name \| [pod=…] message` | not shown |
| `json` | one object per line, traceback inside `exception` | included |
| `logfmt` | `key=value` pairs on one line | included |
| `"%(levelname)s %(run_id)s %(message)s"` | your own `logging` format | the ones you name |

In a custom format every name must exist on each record: pass it in `fields`.

`pod` (Kubernetes) and `job` (Slurm) are added automatically.

## Querying in Loki

With JSON output, Grafana can filter on fields:

```logql
{job="workload-pods"} | json | run_id="r1" | level="ERROR"
```

Pods whose stdout is already collected only need `LOG_FORMAT=json`; `loki_url`
is for processes running where nothing collects stdout. With `loki_url` and a
non-text format, the same formatted line is pushed.
