# Suspicious Login Detection

A Python research prototype that analyzes authentication logs with explainable rules, Isolation Forest, and supervised classifiers. It assigns risk scores, groups related alerts into incidents, stores results in SQLite, and presents them in a password-protected Streamlit dashboard.

An alert indicates investigation priority, not a confirmed attack. The application processes datasets in batches; it does not intercept logins, block accounts, or enforce MFA.

## Quick start

Run commands from this repository's root directory. Use Python 3.10 or newer and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Generate a simulated dataset and results without downloading the RBA dataset:

```bash
python detector.py --demo --db demo_alerts.db
```

Start the dashboard against those results:

```bash
export DASHBOARD_PASSWORD="replace-with-a-strong-password"
export ALERTS_DB="demo_alerts.db"
streamlit run app.py
```

These environment-variable commands use a POSIX shell. In PowerShell, use `$env:DASHBOARD_PASSWORD="..."` and `$env:ALERTS_DB="demo_alerts.db"`.

The dashboard requires `DASHBOARD_PASSWORD`, supplied through the environment or Streamlit secrets. Without it, administrator access is disabled. `ALERTS_DB` is optional and otherwise defaults to `alerts.db` beside `app.py`.

**Output replacement:** every CLI run deletes the database selected by `--db` before validating or processing input. Use a separate output path to preserve previous results and audit history. Demo mode also writes `simulated_login_logs.csv` in the working directory.

## Data sources

### RBA dataset (default mode)

The project uses the public synthesized login dataset associated with Wiefling et al. (2022), based on authentication behavior at a large online service. The dataset documentation describes more than 33 million login attempts and 3.3 million users.

Obtain the CSV from the [RBA dataset project](https://riskbasedauthentication.org/dataset/) and place it at `data/rba-dataset.csv`, or provide its path explicitly:

```bash
python detector.py --rba /path/to/rba-dataset.csv
```

The full CSV is approximately 9 GB uncompressed. The loader scans it in chunks over two passes, then caches a smaller subset at `data/rba_subset.csv`. The selected subset and subsequent feature/model processing are held in memory.

The default subset targets approximately 400,000 events. It retains all events for users with confirmed takeovers, then selects other users with 20–20,000 events. Keeping complete user histories supports behavioral baselines; retaining every takeover user changes the sample's class distribution.

```bash
# Build a smaller subset instead of reusing the existing cache
python detector.py --rows 300000 --rebuild

# Select explicit cache and output paths
python detector.py --subset data/custom_subset.csv --db custom_alerts.db
```

A compatible cached subset is reused even if the requested row target or minimum event count changes. Use `--rebuild` to apply new sampling settings. The target is approximate and may be exceeded by the mandatory takeover-user histories.

| CLI option | Default | Purpose |
| --- | --- | --- |
| `--rba` | `data/rba-dataset.csv` | Source RBA CSV |
| `--demo` | Disabled | Generate simulated events instead |
| `--rows` | `400000` | Approximate subset row target |
| `--min-events` | `20` | Minimum history for sampled non-takeover users |
| `--subset` | `data/rba_subset.csv` | Subset cache path |
| `--rebuild` | Disabled | Rebuild the cached subset |
| `--db` | `alerts.db` | SQLite output path; replaced on each run |

### Simulated demo

The demo generates 25 users over 30 days by default. It includes normal activity, travelers, VPN usage, shared office IPs, device changes, and forgotten-password bursts. Labeled attack scenarios cover brute force, password spraying, compromise after failures, impossible travel, odd-hour access, subtle takeover, and slow spraying.

Missing fields, invalid timestamps and IPs, timezone offsets, and duplicate records exercise preprocessing. Demo mode uses rules and Isolation Forest; the two supervised classifiers are enabled by the labeled RBA holdout workflow.

## Processing pipeline

```text
RBA CSV / simulated events
  -> validation, UTC normalization, deduplication
  -> historical and behavioral features
  -> rules + Isolation Forest + supervised models (RBA holdout mode)
  -> risk score, severity, readable explanations
  -> incident grouping
  -> SQLite storage and evaluation
  -> Streamlit dashboard
```

### Preprocessing and features

Preprocessing validates required fields and IP addresses, normalizes timestamps to UTC, fills missing device/country/network values, removes duplicates, and sorts events chronologically.

Features include:

- Failed-login counts per user and IP over 10-minute windows.
- IP failure counts and distinct targeted users over 24 hours.
- Prior successful logins and unfamiliar IP, device, country, or ASN indicators.
- Deviation from a user's usual login hour, using circular time arithmetic.
- Travel speed between consecutive successful logins, using country centroids.
- Historical familiarity and smoothed failure rates for users and infrastructure.
- Round-trip-time values and deviation from a user's prior latency.

New-source indicators require at least five prior successful logins. For RBA records, the device fingerprint combines browser family, OS family, and device type, with version numbers stripped.

### Rules and risk scores

Defaults are configured in [`sld/config.py`](sld/config.py).

| Signal | Default trigger | Points |
| --- | --- | ---: |
| R1: brute force | At least 5 failures for one user in 10 minutes | 50 |
| R1 heavy | At least 10 failures when R1 fires | +15 |
| R2: password spraying | One IP fails against at least 4 users in 10 minutes | 50 |
| R2 heavy | At least 8 users when R2 fires | +15 |
| R3: success after failures | Success after at least 3 failures in 10 minutes | 20 |
| R3b: unfamiliar source | R3 plus a new IP, device, country, or ASN | +25 |
| R4: impossible travel | Speed above 900 km/h and fewer than 3 previously seen countries | 60 |
| R5: new device at unusual hour | New device and at least 6 hours from usual login time | 20 |
| R6: slow spraying | One IP fails against at least 8 users in 24 hours | 45 |
| R7: new network and device | Successful login with both an unfamiliar ASN and device | 35 |
| Isolation Forest | Anomalous successful login | 25 |
| Attack-IP classifier | Supervised flag | 40 |
| Takeover classifier | Supervised flag | 40 |

Points accumulate and are capped at 100:

| Score | Level | Action |
| --- | --- | --- |
| 0 | None | No signal |
| 1–29 | Low | Watchlist |
| 30–59 | Medium | Alert |
| 60–100 | High | Alert |

Isolation Forest alone therefore produces a watchlist signal. Additional evidence can raise it above the alert threshold.

### Machine learning

[`sld/models.py`](sld/models.py) implements three models:

1. **Isolation Forest:** 300 trees, 2% contamination, fitted on successful logins. It detects unusual combinations of familiarity, timing, travel, and network features without using labels. Its normalized anomaly score is not a compromise probability.
2. **Attack-IP classifier:** histogram gradient boosting trained on all login outcomes against the attack-IP label. Its threshold maximizes F1 on training users' out-of-fold predictions.
3. **Takeover classifier:** histogram gradient boosting trained on successful logins against confirmed takeover labels. Positive examples receive 30× weight; its threshold targets approximately the highest-scoring 1% of training successful logins.

RBA analysis deterministically splits users approximately 50/50 into training and test groups. Supervised training scores use three-fold cross-fitting by user. Test scores come from models fitted on all training users; supervised thresholds are selected using training predictions. Isolation Forest also fits only training users in this mode.

This separates users for model fitting, but is not a fully isolated temporal benchmark: category frequency rankings use the full dataset, and global historical features can incorporate earlier events from either user split.

### Incidents and storage

Alerts sharing a user or IP are connected when consecutive related alerts occur within 30 minutes. Connections are transitive, so a single incident can span longer than 30 minutes.

SQLite tables include `alerts`, `incidents`, `watchlist`, `run_meta`, and `audit_log`. RBA runs also save `eval_events` and `eval_summary`.

RBA storage retains at most 200 highest-scoring alerts per incident and 5,000 watchlist entries. Aggregate totals can exceed stored detail-row counts. Models themselves are not persisted.

Storage helpers support review statuses (`new`, `confirmed`, `false_positive`, `investigating`), parameterized status updates, and an audit log. SHA-256 fingerprints detect changes to selected incident fields when the stored hashes are unchanged; they are not a protected or signed audit trail. The current dashboard does not expose status-update or integrity-check controls.

## Dashboard

The Streamlit application provides:

- **Detection summary:** analyzed records, alerts, incidents, and risk totals.
- **Suspicious alerts:** risk, user, and outcome filters; explanations; up to 500 displayed rows; CSV export of displayed results.
- **Takeover evaluation:** held-out-user comparison of rules, Isolation Forest, supervised models, and the full hybrid.

Database connections are read-only. Displayed and exported IP addresses are masked, and CSV exports neutralize common spreadsheet formula prefixes. Raw addresses remain in SQLite. Authentication uses a shared configured password and a five-failure limit per Streamlit session; this is not a complete production identity or rate-limiting system.

## Saved evaluation snapshot

The `alerts.db` inspected during documentation contained a run generated on **26 November 2026**. These are saved results, not a fresh benchmark of the current environment.

| Measure | Value |
| --- | ---: |
| Analyzed logins | 399,981 |
| Users | 11,043 |
| Alerts across all users | 27,276 |
| Incidents | 17,014 |
| High-risk logins | 4,287 |
| Medium-risk logins | 22,989 |
| Low-risk logins | 7,302 |

On held-out users, there were 68 confirmed takeover events:

| Strategy | Flagged logins | Takeovers detected | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Rules only | 2,037 | 9 | 13.24% | 0.44% |
| Isolation Forest only | 3,283 | 15 | 22.06% | 0.46% |
| Supervised only | 12,345 | 61 | 89.71% | 0.49% |
| Full hybrid | 14,521 | 62 | 91.18% | 0.43% |

The hybrid missed six takeovers and had a 7.16% false-positive rate against takeover labels. Its higher coverage comes with substantial alert volume. A flagged event without a takeover label may still represent another suspicious activity, such as password guessing. These metrics measure takeover detection on the sampled dataset, not all suspicious activity or expected production performance.

## Repository layout

```text
.
├── detector.py                 # CLI and compatibility re-exports
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── alerts.db                   # Saved results
├── data/                       # Local source CSV and subset cache (gitignored)
├── sld/
│   ├── config.py               # Thresholds and geography
│   ├── rba_loader.py           # Chunked dataset loading and sampling
│   ├── simulate.py             # Synthetic demo generation
│   ├── preprocess.py           # Validation and normalization
│   ├── features.py             # Behavioral features
│   ├── models.py               # Unsupervised and supervised models
│   ├── scoring.py              # Rules, explanations, incidents
│   ├── storage.py              # SQLite, review helpers, integrity checks
│   ├── evaluation.py           # Metrics and sensitivity sweeps
│   └── pipeline.py             # Orchestration and CLI implementation
├── detector_monolith_backup.py # Earlier single-file implementation
└── main.py                     # Empty placeholder; use detector.py
```

Runtime dependencies are pandas, NumPy, scikit-learn, matplotlib, seaborn, and Streamlit. The current dashboard primarily uses native Streamlit tables and metrics.

## Verification and limitations

There is no automated test suite in the repository. A non-persistent smoke check can exercise the demo without replacing a database:

```bash
python - <<'PY'
from sld.pipeline import run_pipeline

result = run_pipeline()
print(result["report"])
print("Alerts:", len(result["alerts"]))
print("Incidents:", len(result["incidents"]))
PY
```

Important limitations:

- The RBA dataset has artificial feature values. Its documentation advises against using it in production systems; geography-based findings need particular caution.
- Country-centroid travel estimates are approximate. VPNs, shared networks, and legitimate changes can generate alerts.
- The user holdout does not establish generalization to future time periods or another service.
- Empty datasets, absent successful training events, insufficient class coverage, and identical Isolation Forest scores need stronger defensive handling.
- Numeric login outcomes are clipped into binary values instead of strictly validating membership in `{0, 1}`.
- CLI reruns replace database contents and review history; use separate database paths when preserving runs.
- There is no live ingestion, model serving, notification integration, or production deployment configuration.

## Dataset attribution

Stephan Wiefling, Paul René Jørgensen, Sigurd Thunem, and Luigi Lo Iacono. **Pump Up Password Security! Evaluating and Enhancing Risk-Based Authentication on a Real-World Large-Scale Online Service.** ACM Transactions on Privacy and Security (2022). [DOI: 10.1145/3546069](https://doi.org/10.1145/3546069).

The accompanying dataset and its documentation are licensed under **Creative Commons Attribution 4.0 (CC BY 4.0)**. Consult the dataset's license and attribution requirements when redistributing or publishing results. This dataset license does not establish a license for the application's source code.
