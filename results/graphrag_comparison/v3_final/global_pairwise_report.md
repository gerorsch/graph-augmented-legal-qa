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
| Full | directness | 100 | 9 | 91 | 0 | 0.91 | [0.84, 0.95] |
| Length-controlled | comprehensiveness | 100 | 9 | 90 | 1 | 0.90 | [0.83, 0.94] |
| Length-controlled | diversity | 100 | 8 | 91 | 1 | 0.91 | [0.84, 0.95] |
| Length-controlled | empowerment | 100 | 9 | 90 | 1 | 0.90 | [0.83, 0.94] |
| Length-controlled | directness | 100 | 53 | 46 | 1 | 0.46 | [0.37, 0.56] |

## Reading guide

- D dominates **comprehensiveness / diversity / empowerment** in both settings.
- Under length control, **A1 becomes competitive (or wins) in directness** — the controlled setting strips D's length advantage.
- Recommended claim:

  > Community summaries improve broad legal sensemaking, while concise one-shot RAG remains competitive for directness under strict length budgets.

## Examples

### D wins comprehensiveness — full setting

- **glq_0007** (len_A=2586, len_B=3781, agreement=1.0): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 1 is better because it provides a more comprehensive overview of the evolution of equal protection, detailing early interpretations, landmark cases, and the expansion of the scope to include various forms of discrimination. It discusses significant legal precedents and soc…

- **glq_0006** (len_A=2569, len_B=4317, agreement=1.0): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a more comprehensive overview of the key doctrinal tensions in equal protection jurisprudence, covering multiple aspects such as the balance between individual rights and state interests, the distinction between neutral laws and religious fr…

- **glq_0011** (len_A=914, len_B=4013, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 1 is better because it provides a comprehensive exploration of multiple themes related to the relationship between fundamental rights and judicial scrutiny, including non-discrimination, the balance between individual rights and state interests, evolving interpretations of…

### D wins comprehensiveness — length-controlled

- **glq_0007** (len_A=2586, len_B=3781, agreement=1.0): How have historical interpretations of equal protection evolved in response to societal changes and legal precedents?
  > *judge:* Answer 1 is better because it provides a more detailed exploration of the evolution of equal protection, including specific landmark cases and their implications for broader civil rights. It discusses the initial narrow interpretation and how it expanded over time, addressing var…

- **glq_0006** (len_A=2569, len_B=4317, agreement=0.6): What are the key doctrinal tensions identified in equal protection jurisprudence across different jurisdictions?
  > *judge:* Answer 2 is better because it provides a more structured and detailed exploration of the key doctrinal tensions in equal protection jurisprudence, specifically addressing the balance between individual rights and state interests, and the complexities introduced by legal framework…

- **glq_0011** (len_A=914, len_B=4013, agreement=1.0): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 1 is better because it introduces overarching themes related to fundamental rights and judicial scrutiny, specifically mentioning the principle of non-discrimination and its relevance in the context of European law. It sets a broader framework for understanding the complex…

### A1 wins directness — length-controlled

- **glq_0011** (len_A=914, len_B=4013, agreement=0.8): What overarching themes emerge regarding the relationship between fundamental rights and the varying levels of judicial scrutiny in constitutional law?
  > *judge:* Answer 2 is better because it directly addresses the relationship between fundamental rights and judicial scrutiny by outlining specific concepts such as indirect applicability and the influence of fundamental rights on private law. It provides a clear and structured explanation …

- **glq_0016** (len_A=736, len_B=3398, agreement=1.0): What are the key differences in the application of due process standards between criminal and civil law contexts as reflected in the corpus?
  > *judge:* Answer 1 is better because it provides a clear and concise comparison of the key differences in due process standards between criminal and civil law contexts without unnecessary elaboration. It directly addresses the question by highlighting the differences in the standard of pro…

- **glq_0022** (len_A=560, len_B=3697, agreement=0.6): In what ways do the legal doctrines established in overruled cases continue to influence contemporary judicial review practices?
  > *judge:* Answer 2 is better because it provides a specific example of a legal doctrine (coming to the nuisance) and explains how its underlying principle continues to influence contemporary judicial review practices. This directly addresses the question with clarity and relevance, while A…
