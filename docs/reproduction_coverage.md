# Reproduction coverage

The reanalysis command uses the released dataset and writes an output-specific
`coverage.json`. Its run-summary CSVs reproduce early, late and overall welfare
for the selected public-good decisions; the 987-cell verifier compares three
values per full cell to the frozen reference. The CSVs include smaller runs and
must not be treated automatically as confirmatory cells.

The figure builders use saved compact numerical inputs. The extended builder
recomputes its statistical tables using the original bootstrap draws and seeds;
other figures redraw saved summaries rather than independently re-estimating
every statistic. The E040 and production-label figures use annotation
aggregates, not individual annotations. The command does not regenerate every
formatted thesis table, significance test, or the full Pareto ranking. The 513
public-good human-equivalence comparisons are recomputed from 23 anonymized
human group summaries and 1,140 released agent-group summaries. Individual human participant data can be downloaded from the official HeiDATA
replication package; `rebuild_human_reference.py` verifies the released group
summaries from its version 1.2 archive. Individual annotation records, some
original model responses, and matching trace panels for the six-model resource
data are not included in these packages.

The new source bundle contains source snapshots for 51 recorded revisions; it
omits nonessential image assets, Git history and external model/server assets.
`inventory_released_runs.py` inventories the 1,192 released configurations.
A static check found 1,143 configurations whose recorded experiment keys are
accepted by the recorded source runner, 42 explicit-chain shards supported by
the packaged shard adapter, one configuration with an unsupported runner field,
and six with no recorded source revision or provider. Key acceptance does not
establish that an experiment runs or that it reproduces a historical model:
all 1,192 require appropriate models, environments, and validated serving
settings. A recorded Git revision does not capture possible uncommitted source
changes, and the historical environments have not been installed or tested. The shard adapter has a deterministic mock check, not a historical
model inference check. The runner rejects unsupported recorded fields rather
than changing them. When a provider was not recorded, an explicitly supplied provider is an
assumption; use current code only with the documented acknowledgement.

The complete local figure inventory contains 44 original thesis figure names;
the reanalysis checks that each has a PDF and PNG. Five additional annotation
figure pairs are generated separately. The five E033 and seven E035/E037 table files and eleven
recomputed extended CSV tables were byte-identical to the local thesis sources;
the two recomputed recovery tables matched the released summaries within
1e-10. All 44 thesis PNGs matched archived image pixels in the local comparison. No PDF byte-identity
is claimed.

The privacy scanner is a review aid, not an anonymity guarantee. It scans text,
PNG metadata and raw PDF bytes using patterns, but cannot inspect image content,
all PDF streams, or unextracted archives. The source bundle was assembled from
individually scanned staged text and has nonessential images omitted. Decisions, model text and configuration exports should be reviewed before reuse; public authors and model names are retained. Consult the respective data and model sources for applicable terms.

A one-GPU smoke test with Granite 3.3 8B on an H200, using PyTorch 2.10 and Transformers 4.57.3, completed one VCM period with five valid decisions and no fallbacks. This tests the direct Transformers adapter and current game runner; historical servers and other models remain unverified.
