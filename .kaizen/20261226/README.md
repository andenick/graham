# graham · Kaizen cycle 2026-12-26

Align issuer statements with the correct annual period. Work from `kaizen/2026-12-26` on `main` at `fcf5a1d641bf98165cf3095277f7fc76d0a0df86`. Keep all cycle records under `.kaizen/20261226`. Read the native project instructions before changing inputs.

## Measured scope

**Checkout PASS** on 216 tracked inputs, including 211 inspected blobs. Ten corruption controls, four malformed measurements and one clean control passed. Remaining flags by class — none. Flags can include intentional fixtures or templates. Inspect them before drawing conclusions.

**Project check PASS**. 7 passed, 5 subtests passed in 1.59s.

Regression suite on base with candidate tests only — 11 failed, 1 passed in 2.81s.

## Reproduce

Run at the Git root on a disposable copy with the project dependencies. Use Python 3.12 for a matching checkout audit. Stage only reviewed product edits. The script checks the index, refuses unstaged tracked edits and leaves untracked inputs outside the count.

```sh
python3 .kaizen/20261226/verify.py --self-test
python3 .kaizen/20261226/verify.py --snapshot fcf5a1d641bf98165cf3095277f7fc76d0a0df86 --measure-only
python3 .kaizen/20261226/verify.py --details
```

Project entry check in its own environment

```sh
python -m pytest -q tests/test_panel_contract.py
```

The entry check alone cannot close the acceptance gate. Keep amended filings, units and accession lineage available for review.

## First decision

Duplicate filings can select the wrong duration or issuer context. Repeat the duration and amendment audit for a second issuer with a non-calendar fiscal year.

**Acceptance** — All 33 audited issuer facts reconcile or carry explicit exceptions. No duplicate fiscal year. Start with `README.md` · `Technical/AnuData/S01/L01_load_xbrl.py` · `Technical/AnuData/S01/V01_validate_panel.py`. Read [ADR-001](ADR-001.md), [the metric changes](kaizen_delta.md) and [the paired briefs](briefs.md). The machine-readable work queue and result are in [evidence.json](evidence.json).

## Continuous improvement register

| ID | Domain | Current Gap / Defect | Systematized Specification | Rail | ADR / Track | Wave | Quantitative Pass Gate |
|---|---|---|---|---|---|---|---|
| CIR-001 | Reproduction | Duplicate filings can select the wrong duration or issuer context. | Record the original behavior with the smallest discriminating input. | RAIL-11 | ADR-001 / T1 | W2 | 1 expected failure and 1 unaffected control, or document the unavailable prerequisite. |
| CIR-002 | Contract | A green checkout cannot establish domain correctness. | Repeat the duration and amendment audit for a second issuer with a non-calendar fiscal year. | RAIL-11 | ADR-001 / T1 | W2 | All 33 audited issuer facts reconcile or carry explicit exceptions. No duplicate fiscal year. |
| CIR-003 | Negative control | A test can ignore the wrong output. | Mutate the specific value or condition under test. Check its reason for rejection. | RAIL-12 | ADR-001 / T1 | W2 | 1 targeted rejection, 0 changed protected files. |
| CIR-004 | Preservation | Source or state drift could mask a regression. | Keep amended filings, units and accession lineage available for review. | RAIL-13 | ADR-001 / T1 | W2 | 0 unauthorized changes against pinned inputs. |
| CIR-005 | Repeatability | A cached run may hide a missing dependency. | Repeat the entry check in two fresh roots and compare output identity and counts. | RAIL-14 | ADR-001 / T2 | W3 | 2 equal semantic results, 0 unexplained differences. |
| CIR-006 | Performance | Runtime and working set need a reference. | Record cold cost, then five identical warm runs on one host. Log elapsed time, peak RSS, workload and versions. | RAIL-15 | ADR-001 / T2 | W3 | 5 samples per candidate. Triage median time or memory growth over 10% before accepting. |
| CIR-007 | Independent review | Shared implementation can reproduce the same error twice. | Have a second reviewer derive the expected result from source or a scalar oracle. | RAIL-16 | ADR-001 / T2 | W3 | 2 independent results, 0 unresolved disagreements. |
| CIR-008 | Recovery | A failed rebuild could replace the last accepted result. | Interrupt one run on a copy and rerun from the recorded parent. | RAIL-17 | ADR-001 / T2 | W3 | 1 forced failure, 0 changed accepted outputs, 1 clean recovery. |
| CIR-009 | Handoff | A report can omit a skip, a build or its revision. | Record exact SHA, commands, dependency versions, input digests, counts and exceptions. | RAIL-18 | ADR-001 / T2 | W4 | 100% of claimed checks traceable, 0 unreported skips. |

## Iteration policy

W0 anchors the parent in `before.json` and `baseline.json`. W1 records the candidate in `live.json` and ratchets checkout counts only. W2–W4 are queued. The nine product rails are specifications until supported by executable checks and passing evidence. Never count an unrun or skipped test as a pass.

Choose one item, demonstrate the defect on a disposable base and test an unaffected case. Make the smallest reversible change, then run the full native suite and the checkout gate. Record failed attempts and skips. Tighten a floor only after a repeat pass. Use a new checkpoint and retain prior results. On failure keep the prior limit and record the next discriminating test. Do not merge or publish a release from this workflow.

## Product paths in this candidate

- `README.md`
- `Technical/AnuData/S01/L01_load_xbrl.py`
- `Technical/AnuData/S01/V01_validate_panel.py`
- `tests/test_panel_contract.py`
