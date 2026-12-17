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
| Full | directness | 100 | 14 | 86 | 0 | 0.86 | [0.78, 0.91] |
| Length-controlled | comprehensiveness | 100 | 37 | 63 | 0 | 0.63 | [0.53, 0.72] |
| Length-controlled | diversity | 100 | 35 | 65 | 0 | 0.65 | [0.55, 0.74] |
| Length-controlled | empowerment | 100 | 49 | 51 | 0 | 0.51 | [0.41, 0.61] |
| Length-controlled | directness | 100 | 89 | 11 | 0 | 0.11 | [0.06, 0.19] |

## Reading guide

- D dominates **comprehensiveness / diversity / empowerment** in both settings.
- Under length control, **A1 becomes competitive (or wins) in directness** — the controlled setting strips D's length advantage.
- Recommended claim:

  > Community summaries improve broad legal sensemaking, while concise one-shot RAG remains competitive for directness under strict length budgets.

## Examples

### D wins comprehensiveness — full setting

- **glq_0007** (len_A=501, len_B=4560, agreement=1.0): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 1 is better because it provides a detailed and comprehensive overview of the evolution of equal protection interpretations, including specific landmark cases, societal changes, and the expansion of the concept to include various forms of discrimination. It thoroughly addre…

- **glq_0006** (len_A=665, len_B=3765, agreement=1.0): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a more detailed and comprehensive exploration of the key doctrinal tensions in equal protection jurisprudence. It covers multiple aspects such as the balance between individual rights and state interests, differing standards of review, the a…

- **glq_0011** (len_A=651, len_B=4083, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 1 is better because it provides a comprehensive exploration of multiple themes related to the relationship between fundamental rights and judicial scrutiny, including the balance between individual rights and state interests, judicial independence, the principle of proport…

### D wins comprehensiveness — length-controlled

- **glq_0007** (len_A=501, len_B=4560, agreement=0.6): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 2 is better because it provides a clear overview of the evolution of equal protection, mentioning the initial limited context, the impact of societal values, and the inclusion of marginalized groups. It addresses the question comprehensively without leaving out important p…

- **glq_0006** (len_A=665, len_B=3765, agreement=0.6): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a more detailed exploration of the key doctrinal tensions in equal protection jurisprudence, including the balance between individual rights and state interests, and it begins to address the interpretation of equality principles. It also set…

- **glq_0016** (len_A=519, len_B=3282, agreement=0.6): What are the key differences in the application of due process standards between criminal and civil law contexts as reflected in the corpus?
  > *judge:* Answer 2 is better because it provides a more detailed and structured exploration of the differences in due process standards between criminal and civil law. It introduces the topic with a clear heading and emphasizes the importance of understanding these distinctions, which sugg…

### A1 wins directness — length-controlled

- **glq_0006** (len_A=665, len_B=3765, agreement=1.0): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 1 is better because it directly identifies key doctrinal tensions in equal protection jurisprudence, providing specific examples and comparisons between jurisdictions. It clearly addresses the question without unnecessary elaboration, while Answer 2, although informative, …

- **glq_0011** (len_A=651, len_B=4083, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 2 is better because it directly addresses the overarching themes related to the relationship between fundamental rights and judicial scrutiny, providing specific examples such as the indirect applicability of rights in private law and the tension between national and EU la…

- **glq_0016** (len_A=519, len_B=3282, agreement=1.0): What are the key differences in the application of due process standards between criminal and civil law contexts as reflected in the corpus?
  > *judge:* Answer 1 is better because it directly addresses the key differences in due process standards between criminal and civil law, clearly stating the burden of proof and the consequences involved. It is concise and focused on the question without unnecessary elaboration.…
