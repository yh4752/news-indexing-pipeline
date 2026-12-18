# Japanese headline retrieval · RECONSTRUCTED

Freeze this comparison before scoring. Read only the 331-ID snapshot. Use all Japanese
questions in the original 60, second 60, additional 24 and final 40 (52/48/15/23).
The six O-B broad questions lack exhaustive article labels. Run them but do not score
them. All subsets are retrospective. No tuning or post hoc exclusions based on scores.

1. Plain control: raw query, shared dates and two-stage RRF.
2. Baseline: same retrieval with ES title boost and optional keyword matches from
   fixed entity aliases and topic terms. This is one plausible reconstruction.
3. Enhanced: same boosts plus guided headline expansion, conditional original-query
   retrieval, candidate pooling and evidence checks. Preserve dates and RRF.

Use identical stored date and analysis outputs from the guided configuration for every
pair. No answer model, generation metrics, API latency claims or new model calls.
Report positive Hit@1, Hit@10, relevant / returned, relevant / references, and
negative empty / negative. Inspect all regressions including the final 23 separately.
