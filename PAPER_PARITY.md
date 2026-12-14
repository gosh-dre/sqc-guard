---
doc_id: "paper-parity"
title: "Paper method contract"
kind: "note"
status: "draft"
created: "2026-11-16T14:02:18.392Z"
stamped: "2026-12-14T12:01:53.938Z"
content_sha256_excluding_provenance_block: "a4a2f4b73228ee970753dbe1f96b3e081fbf2fe984a1265389de6103bbc54e20"
provenance_scope: "Public content-integrity record; full authoring provenance retained privately."
supersedes: []
superseded_by: null
evidence: []
---
# Paper method contract

## Reference and scope

The authoritative manuscript source is `paper.tex` inside the accepted `240-source.zip`. Its SHA-256 is `d34cd3c91867efa03d09d62d6ba1ccebbadd79fa85b8de13fa83209454d20e72`; the reviewed extracted copy was checked against that archive. Only active LaTeX and the figure inventory are evidence, not commented-out draft alternatives.

The [Springer publication](https://link.springer.com/chapter/10.1007/978-3-032-37682-4_15) is an ECML PKDD 2026 proceedings chapter in LNCS/LNAI 16949, pages 250-267, first online 6 October 2026. Springer gives the citation year as 2027.

The historical experiment notebook, weights, clinical dataset and saved configuration are not included. Neither identical clinical outputs nor the published figures/counts are claimed.

## Implemented method mapping

| Manuscript reference | Implementation | Evidence |
|---|---|---|
| Batch preparation: chronological 60/40 and minimum 30 reports | data.split_periods and assign_batches | test_workflow |
| Separate chronological Phase 0, shuffled Phase I, chronological Phase II | application.run_workflow | test_workflow |
| Phase 0: confidence SD below 0.1 and class dominance above 95% | phase0 health checks | test_phase0 |
| Mann-Kendall, Levene, autocorrelation, CUSUM | phase0 temporal checks with disclosed choices | test_phase0 |
| Confidence means and OOV token-set equation | metrics.calculate_batch_metrics | test_contract |
| Total batch event count for c-chart | entity_count; per-report mean retained separately | test_contract |
| Detailed Phase I: iterative 3-sigma chart screening, maximum five passes | monitoring.fit_batch_statistics | test_monitoring |
| p/c approximation checks; rejected coordinates remain diagnostic | chart validity and candidate selection | test_monitoring |
| Correlation below 0.85 | diagnostics.select_uncorrelated_metrics | test_monitoring |
| EWMA lambda 0.1 on every selected component | shared fit/monitor recurrence | test_monitoring |
| Ledoit-Wolf covariance and square-root Mahalanobis ABRS | full selected state vector | test_monitoring |
| Empirical 99.73rd percentile UCL | empirical_ucl, without floor or theoretical replacement | test_monitoring |
| Any valid individual chart or ABRS signals | separate Signal_ABRS, Signal_Univariate and OR flag | test_monitoring |
| Signed contribution equation, percentages summing to 100 | attribution.MYTDecomposition | test_contract |
| Low-risk contradiction Tier 2; neutral Tier 3 | actions.ActionStrategist | test_contract |
| 40% Jaccard, 40% cosine, 20% direction profile matching | evaluation profile helpers and application | test_contract, test_workflow |
| Extracted diagnosis versus LLM diagnosis in NLI | pipeline diagnosis-text adapter | test_pipeline |

## Explicit interpretations

These choices make the manuscript executable. They are not represented as uniquely specified by the paper.

- **Refinement:** the detailed Phase-I section specifies univariate 3-sigma exclusion. This takes precedence over the abstract's description of iterative Mahalanobis refinement. Nonconvergence after five passes is an error.
- **EWMA reference:** each coordinate starts from the retained raw Phase-I mean; the centroid and Ledoit-Wolf covariance are fitted to the smoothed Phase-I states. Phase II uses the same starting recurrence. The paper does not fully disambiguate these two means.
- **Confidence subsets:** named class confidence signals use arithmetic means among the named class's observations; NER uses all available report averages. Empty class subsets are missing. The paper does not specify every conditioning denominator.
- **Count versus rate:** the equation defines total batch events for the c-chart, but the figure calls the measure mean_entity_count and discusses a per-report mean. This implementation uses entity_count for total events and keeps mean_entity_count separate, never treating the mean as a total.
- **OOV exposure:** the equation uses per-report token sets. The p-chart uses their token count as exposure, rather than counting reports as token trials. Vocabulary provenance is recorded.
- **Correlation selection:** deterministic greedy screening at 0.85 has explicit ordering. The manuscript does not uniquely define which correlated feature wins.
- **Phase-0 test choices:** alpha 0.05, minimum eight batches, three Levene groups, ACF lag 1, CUSUM k 0.5/h 5 are disclosed defaults. Calibration, severe bimodality, semantic consistency and discriminative effect size require review evidence.
- **Batch tails and ties:** incomplete tails are buffered with IDs recorded. Equal timestamps are ordered deterministically by report ID and boundary ties are reported. The seed is 42 by default; neither choice is a paper constant.
- **Minimum stable history:** the default 20-batch minimum is an implementation guard. A 5k rule present only in commented manuscript text is not a paper requirement.
- **NLI confidence threshold:** the 90th percentile of retained entailment confidence, or explicit configured fallback 0.9, is inherited operational practice; the paper only specifies high confidence.
- **Diagnosis text:** exact extracted spans are joined in source order; a negative classifier result is represented explicitly as a negated finding, and absent extraction as pipeline absence. These templates are adapter conventions, not verbatim paper prompts.
- **MYT:** signed contributions divide by the squared ABRS. Negative contributions and percentages greater than 100 are allowed. Zero distance returns zero contributions, meaning no attribution.
- **Profile similarity:** top three nonzero absolute contributions define the Jaccard sets; magnitude cosine and signed direction agreement use the metric union. Empty profiles score zero. Removed Phase-I profiles are counterfactual replays under the final baseline, explicitly labelled.

## Experimental inventory and unresolved results

The accepted figure reports 13 included coordinates: text_length_mean, text_length_range, oov_rate, prop_relevant, z_conf_rel, mean_conf_nonrelevant, z_conf_ner, prop_positive_entities, z_conf_pos, prop_neutral, prop_entailment, z_conf_ent and z_llm_perp.

Those are the reported experiment's selection, not a hardcoded outcome for arbitrary input. The implementation selects eligible coordinates from the actual data and records exclusions.

The accepted text also reports 5,000 reports, 99 initial baseline batches, 52 retained batches, 64 monitoring batches, UCL 1.30 and 48 signalling batches. Its narrative about signals beginning at batch 26 and its early signal examples are not mutually reconciled. Tests must not hardcode fabricated data to obtain those values.

Reproducing those results requires the original dataset or approved equivalent access, weights and preprocessing identity, exact configuration and figure-generating artifacts. None were used here.

## Release boundary

This standalone repository contains the modular paper implementation and its tests and examples. The source code is licensed under the [MIT License](LICENSE). Public distribution still requires an explanation of model and data access. The DOI's stated code link identifies the intended publication repository; no remote is configured or published by this local preparation.
