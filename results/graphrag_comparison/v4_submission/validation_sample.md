# Validation Sample — strong judge / human review

Total items: 60.

- local: 30
- multihop: 10
- global: 20

Each item ships with `systems[*].response` and `expected.*` fields to be filled by the validator. The `delta_C_minus_A1` or `criteria_v2` fields show what the cheap judge (gpt-4o-mini) reported, so divergence can be measured.

## Stratification breakdown


### local

- ok/IS_TYPE_OF: 2
- miss_paraphrase/DEFINES: 2
- ok/DISTINGUISHED_FROM: 1
- miss_paraphrase/CITES: 1
- miss_paraphrase/RELYING_ON: 1
- miss_form/IS_TYPE_OF: 1
- ok/TRIGGERS_STANDARD: 1
- miss_form/CONFLICTS_WITH: 1
- absent/APPLIES_WHEN: 1
- ok/REFERENCES_STATUTE: 1
- ok/INTERPRETS: 1
- miss_paraphrase/APPLIES_WHEN: 1
- ok/HAS_ELEMENT: 1
- miss_form/CONTRASTS_WITH: 1
- miss_form/INTERPRETS: 1
- miss_paraphrase/IS_TYPE_OF: 1
- miss_paraphrase/APPLIED_IN: 1
- miss_form/REFERENCES_STATUTE: 1
- absent/REFERENCES_STATUTE: 1
- miss_form/DEFINES: 1
- ok/DEFINES: 1
- absent/HAS_ELEMENT: 1
- miss_paraphrase/REFERENCES_STATUTE: 1
- ok/HAS_EXCEPTION: 1
- ok/MODIFIED_BY: 1
- miss_paraphrase/HAS_ELEMENT: 1
- ok/ESTABLISHES_STANDARD: 1
- ok/ESTABLISHED_BY: 1

### multihop

- None: 10

### global

- comp_D_wins=True/direct_A1_wins=True: 6
- comp_D_wins=True/direct_A1_wins=False: 6
- comp_D_wins=False/direct_A1_wins=True: 5
- comp_D_wins=False/direct_A1_wins=False: 3