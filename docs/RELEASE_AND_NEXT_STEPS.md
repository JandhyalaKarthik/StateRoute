# Release guide and next steps

## What to read

- [Why StateRoute?](WHY_STATEROUTE.md) explains the problem and design.
- [Evidence and research decision](../diagnostics/reports/STATE_ROUTE_EVIDENCE_AND_RESEARCH_DECISION_2026-12-10.md) records the results, provenance and limitations.
- [Verification scope](../diagnostics/formal_verification.md) explains the mathematical properties and implementation checks.
- [Research note](../stateroute_ssm_research_paper.md) summarizes the architecture and open question.
- [Experiment reports](../from_scratch_130m/metrics/) and [diagnostic reports](../diagnostics/reports/) preserve individual runs. Earlier observations may have been superseded by later controls.

## Before publishing

Review the staged diff and confirm the intended repository visibility and license. No license grant is implied by the source being visible. The StateRoute package rename changes import paths. Existing scripts using the old package name need updating.

Run the commands in the README on the intended release commit. Record the commit SHA, hardware, skipped tests and solver output. The earlier v1.0 tag refers to the previous name and remains historical. Create a new release tag only after verifying the renamed tree.

## Research decision

The current deliverable is a systems and diagnostic study. Its strongest evidence concerns bounded KV storage, measured costs, and the limitations of fixed-layout retrieval tests. The native B_t routing advantage remains unproven.

If reopening the architecture study, first require a dense teacher that solves the chosen variable-placement task. Then compare B_t, local, prefix plus local, random, prediction error and learned scoring at equal budgets. Report answer retention, accuracy, exact match, uncertainty across seeds, latency and memory. This isolates the value of the signal from position shortcuts and weak teachers.

Prioritize a write-up of the measured results before further training. The current fixed-window proxy is faster in the recorded 32K comparison, and the real-text proxy does not establish a routing win. Further compute needs a specific hypothesis and a stopping criterion.
