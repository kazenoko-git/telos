# AFM 3 Core Advanced single-stream pilot

M5 Pro, macOS 27.2 (26B123). SystemLanguageModel.default.variant matched .coreAdvanced3.
One sequential run of scratch/test_afm_sustained.swift compiled with swiftc -parse-as-library -O.
Temperature 0, fresh session per prompt.

| Prompt | Output tokens | First snapshot (s) | Decode estimate (tok/s) |
|---|---:|---:|---:|
| Counting | 141 | 1.656 | 98.38 |
| Algorithm list | 500 | 0.814 | 59.94 |
| C++ | 67 | 0.842 | 122.94 |
| OS threads | 69 | 0.656 | 117.31 |
| Python | 133 | 0.983 | 63.62 |

The script divides total reported output by time from first snapshot to stream closure.
This includes tokens already in the first snapshot and any time spent closing the stream.
It does not inspect response quality or separate reasoning tokens. Only the algorithm
list hit its cap. No sustained coding baseline or speedup has been established.

For a paired comparison, use identical prompts and matched output lengths, measure
token count differences between timed snapshots, verify answer correctness and
report repeated per-prompt medians. Exclude time to first output.

## C++ response check

A repeat with response logging reproduced the 67-token length. The model declined
to implement the B-tree and offered an explanation or libraries instead. Exclude
this prompt from coding throughput claims. The original output was not retained.
The repeat algorithm list reached 500 tokens at an estimated 62.58 tok/s.
