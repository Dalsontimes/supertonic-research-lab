# Voice-free research examples
[한국어](examples.ko.md) · [Index](../README.md)

Python 3.10+ and the standard library only. No internet, audio, model or GPU is required. These are newly written independent numerical illustrations of research questions, not copies of the original experimental code.

Run from the repository root:

```sh
python3 examples/research_baselines.py all
python3 examples/research_baselines.py v71
python3 examples/research_baselines.py v14
python3 examples/research_baselines.py v4c
python3 -m unittest discover -s tests -p test_research_baselines.py -v
```

| Example | Observation |
|---|---|
| V71 | Aligned rows can have mean row cosine 1 while unequal magnitudes reduce the flattened cosine. |
| V14 | Apply a control value to an arbitrary two-dimensional vector. Zero preserves the reference and the sign changes the direction. |
| V4-C | Compare invented duration and quality indicators separately. Improvement in one does not guarantee improvement in another. |

## Exercises
For V71, scale both rows by the same factor and inspect the flattened cosine. For V14, compare zero, positive and negative controls. For V4-C, test a case where duration error and clarity change in different directions.

All values are invented for illustration, not audio features, model internals or measured performance. These examples are not the original V71/V14/V4-C implementations and provide no speech synthesis. No additional reuse license is granted until the owner selects one.
