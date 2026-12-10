# Experimental lessons and limitations
[한국어](findings.ko.md) · [Index](../README.md)

## Research trajectory
Research during August–September 2026 covered public speech representations, separation of acoustic and temporal conditioning, synthesis evaluation, cross-version comparisons and Apple Silicon execution. These are de-identified methodological lessons from historical internal records. Individual results and numerical measurements with unresolved data rights are deliberately omitted.

| Question | Historical observation | Limit |
|---|---|---|
| Does representation similarity imply listening quality? | Internal similarity and listening preferences did not necessarily agree. | Generalization to unseen human speakers was not established. |
| Should timbre and duration be changed together? | Joint changes complicated causal attribution. | The two conditions are not necessarily independent. |
| Do more iterations guarantee better output? | Later trials did not consistently outperform prior listening baselines. | This is context-specific, not a universal rule. |
| Do equal tensor shapes imply version compatibility? | Coordinate differences across versions mattered. | Compatibility requires independent verification. |
| Do external representations guarantee generalization? | Some approaches did not meet internal promotion gates. | This does not invalidate all external-representation methods. |

## Value of negative results
Controlled representation-space recovery must not be extrapolated to unfamiliar speakers. If listening tests or independent checks do not substantiate an improvement, retain the baseline and investigate the failure.

## Future evaluation
Even with lawfully obtained data, split training and evaluation groups, assess pronunciation, duration and naturalness separately, test across conditions and define acceptance criteria in advance.

These are historical observations, not experiments rerun for this release. Original records and raw data remain private.
