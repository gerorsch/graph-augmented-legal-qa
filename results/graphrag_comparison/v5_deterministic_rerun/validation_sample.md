# Validation Sample — strong judge / human review

Total items: 40.

- local: 30
- multihop: 10

Each item ships with `systems[*].response` and `expected.*` fields to be filled by the validator. The `delta_C_minus_A1` or `criteria_v2` fields show what the cheap judge (gpt-4o-mini) reported, so divergence can be measured.

## Stratification breakdown


### local

- ok/CONTRASTS_WITH: 2
- ok/HAS_ELEMENT: 2
- miss_paraphrase/DEFINES: 2
- ok/DEFINES: 2
- ok/REFERENCES_STATUTE: 2
- miss_form/REFERENCES_STATUTE: 2
- ok/CITES: 1
- ok/IS_TYPE_OF: 1
- miss_form/IS_TYPE_OF: 1
- ok/TRIGGERS_STANDARD: 1
- miss_paraphrase/RELYING_ON: 1
- miss_form/CONFLICTS_WITH: 1
- absent/REFERENCES_STATUTE: 1
- miss_form/CONTRASTS_WITH: 1
- absent/CITES: 1
- ok/INTERPRETS: 1
- ok/DISTINGUISHED_FROM: 1
- miss_form/INTERPRETS: 1
- absent/HAS_ELEMENT: 1
- miss_paraphrase/APPLIED_IN: 1
- ok/HAS_EXCEPTION: 1
- miss_paraphrase/HAS_ELEMENT: 1
- ok/ESTABLISHES_STANDARD: 1
- ok/ESTABLISHED_BY: 1

### multihop

- None: 10