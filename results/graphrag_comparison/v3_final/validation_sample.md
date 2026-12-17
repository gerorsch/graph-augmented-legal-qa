# Validation Sample — strong judge / human review

Total items: 60.

- local: 30
- multihop: 10
- global: 20

Each item ships with `systems[*].response` and `expected.*` fields to be filled by the validator. The `delta_C_minus_A1` or `criteria_v2` fields show what the cheap judge (gpt-4o-mini) reported, so divergence can be measured.

## Stratification breakdown


### local

- miss_form/DEFINES: 2
- absent/REFERENCES_STATUTE: 2
- ok/REFERENCES_STATUTE: 2
- miss_paraphrase/REFERENCES_STATUTE: 2
- miss_form/REFERENCES_STATUTE: 2
- ok/HAS_ELEMENT: 2
- ok/CONTRASTS_WITH: 2
- miss_form/INTERPRETS: 1
- ok/ESTABLISHES_STANDARD: 1
- miss_paraphrase/DEFINES: 1
- miss_form/IS_TYPE_OF: 1
- miss_form/CONFLICTS_WITH: 1
- ok/DISTINGUISHED_FROM: 1
- miss_paraphrase/CITES: 1
- miss_paraphrase/HAS_ELEMENT: 1
- absent/DEFINES: 1
- miss_paraphrase/RELYING_ON: 1
- ok/CITES: 1
- ok/DEFINES: 1
- absent/HAS_ELEMENT: 1
- absent/CITES: 1
- ok/IS_TYPE_OF: 1
- ok/ESTABLISHED_BY: 1

### multihop

- None: 10

### global

- comp_D_wins=True/direct_A1_wins=False: 7
- comp_D_wins=True/direct_A1_wins=True: 6
- comp_D_wins=False/direct_A1_wins=True: 6
- comp_D_wins=False/direct_A1_wins=False: 1