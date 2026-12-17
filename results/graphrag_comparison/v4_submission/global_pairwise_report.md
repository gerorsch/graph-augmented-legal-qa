# Global Pairwise Report — D (community summaries) vs A1 (one-shot RAG)

Judge: `gpt-4o-mini` (5 reps/judgment, randomized order = True).

Two settings reported:
1. **Full answer** — no length control; D's answers are typically longer.
2. **Length-controlled** — both answers truncated to ≤ 1500 chars before judging.

## Win-rate table (B = D, A = A1)

| Setting | Criterion | n | wins_A | wins_B | ties | win_rate_B | Wilson IC95(B) |
|---|---|---:|---:|---:|---:|---:|---|
| Full | comprehensiveness | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | diversity | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | empowerment | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | directness | 100 | 8 | 92 | 0 | 0.92 | [0.85, 0.96] |
| Length-controlled | comprehensiveness | 100 | 18 | 81 | 1 | 0.81 | [0.72, 0.87] |
| Length-controlled | diversity | 100 | 17 | 82 | 1 | 0.82 | [0.73, 0.88] |
| Length-controlled | empowerment | 100 | 15 | 84 | 1 | 0.84 | [0.76, 0.90] |
| Length-controlled | directness | 100 | 58 | 41 | 1 | 0.41 | [0.32, 0.51] |

## Reading guide

- D dominates **comprehensiveness / diversity / empowerment** in both settings.
- Under length control, **A1 becomes competitive (or wins) in directness** — the controlled setting strips D's length advantage.
- Recommended claim:

  > Community summaries improve broad legal sensemaking, while concise one-shot RAG remains competitive for directness under strict length budgets.

## Examples

### D wins comprehensiveness — full setting

- **glq_0007** (len_A=693, len_B=4346, agreement=1.0): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 1 is better because it provides a thorough and detailed exploration of the evolution of equal protection interpretations, discussing foundational cases, legislative impacts, and the influence of societal changes. It covers a wider range of cases and concepts, including the…

- **glq_0006** (len_A=815, len_B=3934, agreement=1.0): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a detailed exploration of multiple key doctrinal tensions in equal protection jurisprudence, including the balance between individual rights and state interests, the interpretation of legal rights, and the interplay between national laws and…

- **glq_0011** (len_A=864, len_B=3681, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 1 is better because it provides a detailed and comprehensive analysis of the relationship between fundamental rights and judicial scrutiny, covering multiple themes such as balancing individual rights with state interests, judicial independence, the role of judicial review…

### D wins comprehensiveness — length-controlled

- **glq_0007** (len_A=693, len_B=4346, agreement=0.6): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 2 is better because it provides a more comprehensive overview of the evolution of equal protection interpretations, mentioning specific landmark cases and their implications, while also emphasizing the broader societal changes that influenced these legal interpretations. A…

- **glq_0006** (len_A=815, len_B=3934, agreement=1.0): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a more comprehensive overview of the key doctrinal tensions in equal protection jurisprudence, discussing the balance between individual rights and state interests, and referencing specific legal frameworks like the European Convention on Hu…

- **glq_0011** (len_A=864, len_B=3681, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 1 is better because it provides a more detailed exploration of the themes related to fundamental rights and judicial scrutiny, including specific references to the European Convention on Human Rights and the balance between individual rights and state interests. In contras…

### A1 wins directness — length-controlled

- **glq_0007** (len_A=693, len_B=4346, agreement=1.0): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 2 is better because it provides a clear and concise overview of how historical interpretations of equal protection have evolved, specifically mentioning key cases and their implications. It directly addresses the question without unnecessary elaboration, while Answer 1 is …

- **glq_0011** (len_A=864, len_B=3681, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 2 is better because it directly addresses the overarching theme of the relationship between fundamental rights and judicial scrutiny in a concise manner. It clearly outlines the nature of this relationship and the complexities involved, while Answer 1 provides a more elabo…

- **glq_0016** (len_A=548, len_B=3678, agreement=1.0): What are the key differences in the application of due process standards between criminal and civil law contexts as reflected in the corpus?
  > *judge:* Answer 1 is better because it directly addresses the key differences in the application of due process standards between criminal and civil law contexts, providing a clear comparison of how these standards are applied in practice. It succinctly highlights the focus on the defenda…
