# Methodology — LLM Synthetic Training Data with Validators

Three moving parts:
1. **Teacher** — labels new candidate texts.
2. **Validators** — programmatic filters that drop low-quality rows.
3. **Student** — smaller model trained on `seeds ∪ accepted_generated`.

> Production teacher = any hosted endpoint (GPT-4o-mini, Mistral-Large, Llama-3-Instruct, etc.).
> Notebook stand-in = sklearn `LogisticRegression` trained on seeds — chosen for Dataiku DSS compatibility (no external API calls).

---

## 1. Seed dataset
- 4 classes, 2,500 examples each → 10,000 rows total.
- Vocabulary-controlled templates: each class has a bag of ~80 noun phrases + ~40 verb phrases + ~20 sentence connectors. The class-discriminating tokens give the teacher a real signal.
- Schema: `seed_id, text, label, source` where `source ∈ {template_v1}`.

## 2. Candidate generation
- Per-class quota controls generation budget.
- Each candidate is built by template-mutation: swap a noun phrase, inject a connector, substitute synonyms (vocabulary-controlled).
- Output schema: `gen_id, text, label_proposed, generator_pass`.

## 3. Validators
Each candidate is scored by a stack of independent rules; the **validator score** is the mean of pass indicators.

### 3.1 Length validator
$$ \text{pass}_{\text{len}} = \mathbb{1}[L_{\min} \le |t|_{\text{tokens}} \le L_{\max}] $$
defaults: $L_{\min} = 3$, $L_{\max} = 60$.

### 3.2 Language validator (notebook)
A small character-n-gram English detector (sklearn `LogisticRegression` over char-3 grams trained on seeds + a non-English noise set). Threshold $p_{\text{en}} \ge 0.7$.

### 3.3 Schema validator
Asserts text is a single line, no control characters, no template placeholder strings (`{{...}}`).

### 3.4 Label-consistency validator
The seed-trained teacher re-classifies the candidate; if `argmax(proba) == label_proposed` and `max(proba) >= 0.6`, pass.

### 3.5 Acceptance rule
$$ \text{accepted} = \mathbb{1}\!\left[\text{pass}_{\text{len}} \wedge \text{pass}_{\text{lang}} \wedge \text{pass}_{\text{schema}} \wedge \text{pass}_{\text{label}}\right] $$

## 4. Student model
- Pipeline: `TfidfVectorizer(ngram_range=(1,2), max_features=20000)` → `LogisticRegression(C=1.0, class_weight='balanced')`.
- Trained on `seeds ∪ accepted_generated`.
- Eval on a held-out 2,000-row test split (label-balanced) drawn from the seeds before augmentation.

## 5. Downstream uplift estimate
The API returns:
$$ \text{uplift} = \text{F1}_{\text{macro}}(\text{seeds}\cup\text{accepted}) - \text{F1}_{\text{macro}}(\text{seeds only}) $$
computed on the fixed test split — so the data quality lead sees the lift in real units, not vibes.

## 6. References
- Snorkel: weak supervision (Ratner et al., 2017)
- Self-training: Yarowsky 1995, modern variants in Xie et al. 2020
- Distillation as teacher-student: Hinton et al. 2015
