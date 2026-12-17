# Hard De-Lexicalized Local Benchmark Design

> ⚠️ **v3 status:** the benchmark *design* (§2–7) is version-neutral and reusable
> on `legal_kg_v3`. The **reported results are from v2_1_public_safe** and have
> NOT been regenerated for v3 — re-run the generator against the v3 release before
> citing numbers. The standard `local` benchmark already exists for v3
> (see the v3 release notes).

## Objective

The ordinary `local` benchmark tests whether a retriever can recover a gold
chunk when the query is anchored in a validated KG triple. The `local_hard`
benchmark makes the question more explanatory, but the first run showed that
these questions often contain strong lexical anchors such as exact case names,
article numbers, amendment names, or statutory labels. This can make
BM25+Vector retrieval easier rather than harder.

`local_hard_delexicalized` is designed to test a stronger condition:

> Can a retrieval method recover the supporting legal passage when the query
> asks for a legal function or consequence but hides the exact gold answer
> entity?

This benchmark is intended to stress graph-augmented retrieval more directly,
especially future V6/GNN variants that can use graph topology or semantic
neighbors rather than relying only on exact lexical overlap.

## Core Idea

Each query is still generated from one public-safe KG triple:

```text
subject --relation--> object
```

The gold chunk remains the first supporting chunk for that triple. The `object`
remains the gold answer entity. However, the query must not reveal the exact
object surface form.

For example:

| Original triple | Ordinary hard query | De-lexicalized hard query |
|---|---|---|
| `Verein Klimaseniorinnen --INTERPRETS--> Article 8` | How does Article 8 shape climate-related state obligations in Verein Klimaseniorinnen? | In the Swiss climate-change litigation, which Convention protection did the Court interpret as covering serious climate-related harms? |
| `DocChunk --REFERENCES_STATUTE--> First Amendment` | How does the First Amendment affect corporate political speech restrictions? | Which constitutional free-speech protection frames the dispute over corporate political spending restrictions? |
| `DocChunk --CITES--> Chrysler Credit Corp. v. Koontz` | How does Chrysler Credit Corp. v. Koontz interpret breach of the peace? | Which Illinois precedent is used to explain when self-help repossession may breach the peace? |

The question is still answerable from the gold passage, but exact target names
are hidden.

## Recommended Tier

Use one primary tier for the A1/B dataset paper:

`local_hard_delexicalized_target_hidden`

In this tier:

- the gold answer entity is hidden;
- exact reporter citations are hidden;
- exact article/section/amendment labels identifying the answer are hidden;
- one non-answer legal anchor may remain if needed for answerability;
- the query asks for the missing authority, provision, precedent, doctrine, or
  legal source.

This is stricter than `local_hard`, but still fair to current retrievers. It
does not fully erase the legal issue, jurisdiction, or doctrinal context.

## Future Tier

For V6/GNN work, define a stricter optional tier:

`local_hard_delexicalized_no_anchor`

In this tier:

- both subject and object exact names are hidden when possible;
- the query is phrased only through legal issue, doctrinal effect, factual
  posture, or institutional context;
- retrieval relies much more on semantic matching and graph topology.

This tier is not ideal for the current B baseline, because B's KG channel is
entity-seed based. It is better suited to GNN or graph-neighborhood retrieval.

## Generation Rules

For each candidate triple:

1. Preserve the same selection logic as the local benchmark:
   - public-safe triples only;
   - valid gold chunk;
   - non-empty evidence;
   - balanced relation distribution;
   - document/entity/relation caps.
2. Generate one question under 55 words.
3. Hide the gold answer entity.
4. Hide close punctuation variants of the answer entity.
5. Hide reporter citations and citation fragments if they identify the answer.
6. Hide exact statute labels, including article, section, rule, and amendment
   numbers, when those labels identify the answer.
7. Ask for a legal function or missing authority rather than a generic lookup.
8. Store the hidden answer in `gold_answer_entity` and `answer_hint`.

After smoke validation, the implemented generator additionally excludes some
high-leak `REFERENCES_STATUTE` targets from this tier:

- `First Amendment`
- `Fourth Amendment`
- `Fifth Amendment`
- `Ninth Amendment`

These authorities are valuable in the ordinary local benchmark, but they are
poor candidates for target-hidden de-lexicalization because their doctrinal
signatures are too recognizable even when the exact amendment name is removed.

## Forbidden Query Forms

Reject or regenerate if the query:

- contains the exact `gold_answer_entity`;
- contains `object_canonical` without its type prefix;
- contains a reporter citation from the evidence string;
- contains the same article/section/amendment label as the target statute;
- gives away the answer through an acronym when the acronym uniquely identifies
  the target;
- asks only "What is X?" or "Which case/statute is cited?";
- cannot be answered from the gold chunk.

## Relation-Specific Templates

### `INTERPRETS`

Goal: hide the statute/provision being interpreted, optionally retain the case
or factual/legal issue.

Good shape:

> In [case or issue], which legal protection did the court interpret as
> extending to [consequence]?

Avoid:

> How does Article 8 apply in Verein Klimaseniorinnen?

### `REFERENCES_STATUTE`

Goal: hide the statute/provision and ask for the governing source.

Good shape:

> Which constitutional protection frames the analysis of corporate political
> spending restrictions?

Avoid:

> What role does the First Amendment play?

### `CITES`

Goal: hide the cited case and ask which precedent supports a proposition.

Good shape:

> Which Illinois precedent is used to explain when self-help repossession may
> breach the peace?

Avoid:

> How is Chrysler Credit Corp. v. Koontz relevant?

## Expected Effects

Compared with `local` and `local_hard`, we expect:

| Metric | Expected direction |
|---|---|
| A1 HR@3 | Lower |
| A1 MRR@3 | Lower |
| B HR@3/MRR@3 | Potentially higher than A1 when a retained non-answer anchor can seed useful KG expansion |
| AR | May remain high due to judge permissiveness |
| CR/G | More informative than AR for this tier |

If A1 remains strong, the benchmark is still too lexical. If B improves CR/G but
not HR@3, the graph is adding plausible context without recovering the exact
gold chunk. If B improves HR@3/MRR, that is evidence that graph expansion helps
under lexical-obfuscation conditions.

## Evaluation Protocol

Recommended first pass:

```bash
.venv/bin/python scripts/build_layer5_v2.py \
  --release-dir data/releases/legal_kg_v2_1_public_safe \
  --dataset-version legal_kg_v2_1_public_safe \
  --only local_hard_delexicalized \
  --local-target 40 \
  --generation-mode llm \
  --model gpt-4o-mini \
  --max-per-doc 10 \
  --max-per-entity 5 \
  --max-per-relation 20 \
  --excerpt-chars 1500
```

Manually inspect 20 generated queries. Measure:

- percentage that leak the hidden answer;
- percentage that remain answerable;
- percentage that are too generic;
- relation balance.

If acceptable, generate the full 200-query set:

```bash
.venv/bin/python scripts/build_layer5_v2.py \
  --release-dir data/releases/legal_kg_v2_1_public_safe \
  --dataset-version legal_kg_v2_1_public_safe \
  --only local_hard_delexicalized \
  --local-target 200 \
  --generation-mode llm \
  --model gpt-4o-mini \
  --max-per-doc 10 \
  --max-per-entity 5 \
  --max-per-relation 80 \
  --excerpt-chars 1500
```

Then rebuild splits:

```bash
.venv/bin/python scripts/build_layer5_v2.py \
  --release-dir data/releases/legal_kg_v2_1_public_safe \
  --dataset-version legal_kg_v2_1_public_safe \
  --only splits
```

Run A1/B:

```bash
.venv/bin/python scripts/exp_dataset_v2_a1_b_local.py \
  --release-dir data/releases/legal_kg_v2_1_public_safe \
  --benchmark local_hard_delexicalized \
  --split test \
  --variants A1 B \
  --output-dir results/graphrag_comparison/legal_kg_v2_1_public_safe_local_hard_delexicalized200 \
  --generator-model gpt-4o-mini \
  --judge-model gpt-4o-mini \
  --max-new-tokens 224
```

## Reporting in the Paper

Report this tier separately from `local`.

Recommended wording:

> We additionally construct a hard de-lexicalized local benchmark in which the
> gold answer entity is hidden from the query. This tier tests whether retrieval
> methods can recover legally relevant evidence when exact case/statute names are
> absent or only indirectly described.

Do not merge this with the ordinary local benchmark, because it tests a
different retrieval condition.

## Full Run Result

The 200-query run was completed for `legal_kg_v2_1_public_safe`.

Generation summary:

| item | value |
|---|---:|
| candidate triples | 41,099 |
| selected queries | 200 |
| generation failures | 0 |
| de-lexicalization rejections | 15 |
| split | 29 dev / 171 test |

Relation balance:

| relation | queries |
|---|---:|
| `INTERPRETS` | 67 |
| `REFERENCES_STATUTE` | 67 |
| `CITES` | 66 |

A1/B on the test split:

| variant | n_ok | failures | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1_bm25_vector` | 170 | 1 | 0.939 | 0.825 | 0.787 | 0.541 | 0.432 |
| `B_plus_kg` | 170 | 1 | 0.941 | 0.829 | 0.799 | 0.541 | 0.432 |

The single failure was the same query in both variants (`ldxv2_0017`), caused by
truncated JSON from the LLM judge after retries. The comparison therefore
remains paired over 170 queries.

Key interpretation:

- `local_hard_delexicalized` is substantially harder than `local_hard` for
  exact gold-anchor retrieval: A1 HR@3 drops from 0.807 to 0.541.
- B does not improve HR@3/MRR@3 over A1 on this tier.
- B gives a small gain in answer and grounding metrics: AR +0.002, CR +0.005,
  G +0.012.
- This supports using the de-lexicalized tier as the main stress test for V6/GNN
  rather than as proof that the current B expansion already solves hidden-anchor
  retrieval.

Detailed run summary:

`results/graphrag_comparison/legal_kg_v2_1_public_safe_local_hard_delexicalized200/local_hard_delexicalized200_summary.md`
