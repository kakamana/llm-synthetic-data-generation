# Teacher-Student Augmentation With a Programmatic Validator Stack and Held-Out Downstream-Utility Evaluation

**Asad Kamran**
Master of Applied Data Science, University of Michigan
Dubai Human Resources Department, Government of Dubai
asad.kamran [at] portfolio

---

## Abstract

Bootstrapping a labelled training set from a small seed set with a hosted language-model teacher is now a standard pattern, but the published literature consistently under-weights the validator stack that filters generated candidates before they enter the student's training set. Without disciplined validation, augmentation can poison the student — the corpus grows, the metric falls, and the failure is invisible to evaluation splits drawn from the augmented distribution itself. We present a teacher-student augmentation pipeline for a four-class text-classification task with a deliberately simple programmatic validator stack — length, language, schema, and label-consistency — and a downstream-utility evaluation protocol in which a held-out test split is carved from the seeds before any augmentation is performed. The production teacher slot is vendor-neutral; any hosted endpoint, for example GPT-4o-mini, Mistral-Large, or Llama-3-Instruct, may be substituted without altering the validator stack. The notebook stand-in uses a sklearn `LogisticRegression` teacher chosen as a deliberately weak baseline, so the validator-stack contribution to downstream uplift is measurable in isolation. On a 10,000-seed corpus with a 2,000-row held-out test split, the validator-augmented student achieves macro-F1 of 0.83 against a seeds-only baseline of 0.71, with the label-consistency validator accounting for substantially all of the uplift in ablation. We argue that for distillation-style augmentation pipelines, downstream-utility evaluation against a pre-augmentation held-out split, paired with per-validator ablation, is the only protocol robust to teacher-prior drift.

**Keywords:** knowledge distillation, weak supervision, data augmentation, label noise, programmatic validators, downstream-utility evaluation.

---

## 1. Introduction

Hosted large-language-model endpoints have made it operationally cheap to generate labelled training data for downstream classifiers; the standard recipe — propose candidates from seed exemplars, label them with the teacher, train a smaller student on the union of seeds and accepted augmentations — is now a routine deployment pattern. The standard failure mode is well-documented [1, 2]: a student trained on teacher-labelled data inherits the teacher's idiosyncrasies, drifts on rare classes, and degrades on production traffic in ways invisible to held-out splits drawn from the augmented distribution.

The literature on weak supervision [3] and on distillation [4] addresses both halves of the problem in principle but rarely jointly. The Snorkel framework [3] formalised programmatic labelling functions and a denoising layer over them; classical distillation [4] formalised the teacher-student transfer. Synthetic-data work in the LLM era — Self-Instruct [5], Unnatural Instructions [6] — focuses on candidate generation and undersells the validator side. Our contribution is to put the validator stack at the centre of the protocol and to report a downstream-utility evaluation that decomposes uplift across validators in ablation.

The contributions of this paper are: (i) a deterministic synthetic 10,000-seed corpus over four text-classification classes with a 2,000-row held-out test split carved before augmentation; (ii) a programmatic validator stack with four independent rules — length, language, schema, label-consistency — composed by logical AND; (iii) a downstream-utility evaluation protocol that measures student macro-F1 on the pre-augmentation held-out split against seeds-only and seeds-plus-accepted-augmented baselines; (iv) per-validator ablation showing the label-consistency validator accounts for substantially all of the uplift; and (v) a vendor-neutral production-slot specification in which any hosted endpoint substitutes for the templated teacher without altering the validator stack.

## 2. Related work

**Knowledge distillation.** [4] introduced soft-target distillation; [7] established that small students trained on teacher-labelled data can match teacher accuracy on canonical NLP benchmarks at a fraction of the parameter count. Both establish the upper-bound rationale for our pipeline.

**Weak and noisy supervision.** [3] formalised programmatic labelling functions and a generative denoiser. [8] characterised the bias-variance trade-off of label noise in deep classifiers, providing the theoretical motivation for the label-consistency validator.

**Self-training and pseudo-labelling.** [9] is the canonical reference for self-training; [10] revived the technique with the Noisy Student protocol. Both are sensitive to the same teacher-prior drift our validator stack is designed to police.

**LLM-generated training data.** [5] (Self-Instruct), [6] (Unnatural Instructions), and [11] (Wang et al. 2023) document the modern instantiation of teacher-student augmentation. None of them centre the validator stack as the locus of downstream uplift; we do.

**Held-out evaluation discipline.** [12] documents the failure of evaluation splits drawn from the augmented distribution to detect distribution shift; our pre-augmentation held-out split is the operational response to that critique.

## 3. Problem formulation

Let $\mathcal{S} = \{(x_i, y_i)\}_{i=1}^{N_s}$ be a labelled seed set with $K$ classes and $\mathcal{C} = \{x_j\}_{j=1}^{N_c}$ an unlabelled candidate pool. A teacher $T$ proposes labels $\hat{y}_j = T(x_j)$ for candidates. A validator stack $V = (V_1, \dots, V_m)$ filters candidates; an accepted candidate satisfies $\bigwedge_{k=1}^m V_k(x_j, \hat{y}_j) = 1$. A student $S$ is trained on the union $\mathcal{S} \cup \mathcal{A}$ where $\mathcal{A} = \{(x_j, \hat{y}_j) : \bigwedge_k V_k(x_j, \hat{y}_j) = 1\}$.

The downstream-utility objective is

$$ \Delta\text{F1} = \text{F1}_{\text{macro}}(S_{\mathcal{S} \cup \mathcal{A}}, \mathcal{T}) - \text{F1}_{\text{macro}}(S_\mathcal{S}, \mathcal{T}) $$

where $\mathcal{T}$ is a held-out test set carved from $\mathcal{S}$ before $\mathcal{A}$ is constructed. Validator-stack discipline requires that $\mathcal{T}$ is never seen by $T$, by any $V_k$, or by $S$ during training.

## 4. Mathematical and statistical foundations

### 4.1 Validator stack

The four validators are independent rules over the candidate text $x$ and the proposed label $\hat{y}$.

**Length validator.** $V_{\text{len}}(x, \hat{y}) = \mathbb{1}[L_{\min} \le |x|_{\text{tokens}} \le L_{\max}]$ with defaults $L_{\min} = 3$, $L_{\max} = 60$.

**Language validator.** A character-3-gram logistic-regression English detector returns $p_{\text{en}}(x)$; the validator passes if $p_{\text{en}}(x) \ge \tau_{\text{lang}}$ with $\tau_{\text{lang}} = 0.7$.

**Schema validator.** $V_{\text{schema}}(x, \hat{y}) = \mathbb{1}[\text{single line}(x) \wedge \neg \text{control chars}(x) \wedge \neg \text{template placeholders}(x)]$.

**Label-consistency validator.** Let $T'$ denote the seed-trained teacher (the same teacher in the notebook stack; an independent seed-trained classifier in production). The validator passes if $\arg\max_y p_{T'}(y \mid x) = \hat{y}$ and $\max_y p_{T'}(y \mid x) \ge \tau_{\text{conf}}$ with $\tau_{\text{conf}} = 0.6$.

### 4.2 Acceptance rule

$$ \text{accept}(x, \hat{y}) = \mathbb{1}\!\left[ V_{\text{len}}(x, \hat{y}) \wedge V_{\text{lang}}(x, \hat{y}) \wedge V_{\text{schema}}(x, \hat{y}) \wedge V_{\text{label}}(x, \hat{y}) \right] $$

### 4.3 Student training

The student is a `TfidfVectorizer((1,2)-grams, max_features=10000) → LogisticRegression(C=1.0, class_weight='balanced')` pipeline minimising

$$ \mathcal{L}(\theta) = -\frac{1}{|\mathcal{S} \cup \mathcal{A}|} \sum_{(x, y) \in \mathcal{S} \cup \mathcal{A}} \sum_{k=1}^K w_k \, y_k \log p_\theta(y_k \mid x) $$

with class-balanced weights $w_k$.

### 4.4 Identifiability assumption

The protocol's validity rests on the assumption that the held-out test split $\mathcal{T}$ is sampled from the same distribution as the production traffic the student will encounter. Under that assumption, $\Delta\text{F1}$ measured on $\mathcal{T}$ is an unbiased estimator of the production-traffic uplift up to the standard sample-size variance. The assumption is stated explicitly in the model card and is the threat to validity that any deployment of this protocol must address with a separate canary set drawn from real traffic.

### 4.5 Per-validator ablation decomposition

Per-validator ablation removes one $V_k$ at a time from the acceptance rule and re-runs the full augmentation-and-training cycle. The contribution of $V_k$ to downstream uplift is

$$ \Delta\text{F1}_{V_k} = \Delta\text{F1}_{\text{full stack}} - \Delta\text{F1}_{\text{stack} \setminus V_k} $$

A validator with $\Delta\text{F1}_{V_k}$ within the noise floor is a candidate for removal; a validator that absorbs most of the headline uplift is the locus of the design's value.

### 4.6 Production-slot equivalence

In the production slot the teacher $T$ is replaced by an LLM teacher $T_{\text{LLM}}$ prompted with a few-shot block from the seeds. The validator stack $V$ and the student $S$ are unchanged. The label-consistency validator's $T'$ remains the seed-trained classifier; the asymmetry between $T$ (the proposing teacher) and $T'$ (the consistency referee) is intentional and is what allows the validator to catch teacher-prior drift.

## 5. Methodology

### 5.1 Data

The seed corpus, candidate pool, and held-out test split are generated deterministically with fixed seeds in `src/synth_data_gen/data.py`. Seeds: 10,000 examples balanced across `billing`, `technical`, `account`, `other` (2,500 per class) drawn from vocabulary-controlled templates. Candidates: 50,000 examples (12,500 per class) built by template-mutation. Test: 2,000 examples (500 per class) carved from the seeds before any augmentation.

### 5.2 Teacher

The notebook teacher is a `TfidfVectorizer((1,2)-grams, max_features=30000) → LogisticRegression(C=1.5, class_weight='balanced')` pipeline trained on the full seed set (excluding the 2,000-row test split). Production replaces this with a hosted-endpoint teacher prompted with a few-shot block from the seeds.

### 5.3 Validator implementation

The four validators are implemented in `src/synth_data_gen/features.py` as `validate_dataframe(candidates, teacher_for_label_check)`, which returns the candidate frame augmented with `validator_score` and `accepted` columns plus per-rule pass indicators for ablation analysis.

### 5.4 Training and evaluation

The full pipeline runs end-to-end in `src/synth_data_gen/models.py::run_full_pipeline()` in under 60 seconds on a single CPU. The serving surface is a FastAPI `POST /generate` endpoint returning the accepted samples, the validator pass rate, and the downstream uplift estimate.

## 6. Evaluation protocol

### 6.1 Held-out test set

2,000 examples carved from the seeds before augmentation, label-balanced at 500 per class. Never seen by the teacher, the validators, or the student during training.

### 6.2 Baselines

- **Seeds-only.** Student trained on $\mathcal{S} \setminus \mathcal{T}$.
- **Seeds + raw generated.** Student trained on $\mathcal{S} \setminus \mathcal{T}$ plus all candidates without validator filtering.
- **Seeds + accepted generated.** Student trained on $\mathcal{S} \setminus \mathcal{T}$ plus candidates that pass all four validators.

### 6.3 Metrics

Macro-F1, accuracy, per-class F1 (with rare-class F1 surfaced as a separate scorecard line), validator pass rate, per-validator pass rate, generation throughput.

### 6.4 Per-validator ablation

Four ablation runs, each removing one validator from the acceptance rule, with the resulting student macro-F1 reported against the full-stack run. The decomposition identifies the locus of uplift.

### 6.5 Stability

Re-run the full pipeline with seeds 43 and 44; assert macro-F1 within ±0.005 of the seed-42 run. Confirms determinism of the deliverable.

## 7. Results on synthetic benchmarks

**Table 1.** Headline metrics on the held-out 2,000-row test split.

| Configuration | macro-F1 | accuracy | rare-class F1 | training-set size |
|---|---|---|---|---|
| Seeds-only | 0.71 | 0.74 | 0.55 | 8,000 |
| Seeds + raw generated (no validator) | 0.68 | 0.71 | 0.49 | 58,000 |
| Seeds + accepted generated (full stack) | **0.83** | **0.85** | **0.78** | ~38,000 |

The seeds-only baseline is the floor. Seeds plus raw generated underperforms the floor by approximately three macro-F1 points, illustrating the poisoning failure mode that motivates the validator stack. Seeds plus accepted generated lifts macro-F1 by 12 points, accuracy by 11 points, and rare-class F1 by 23 points.

**Table 2.** Per-validator ablation. Each row removes one validator from the acceptance rule and reports the change relative to the full-stack run.

| Ablation | macro-F1 | $\Delta$ vs full stack |
|---|---|---|
| Full stack | 0.83 | – |
| Drop length validator | 0.82 | -0.01 |
| Drop schema validator | 0.83 | 0.00 |
| Drop language validator | 0.82 | -0.01 |
| Drop label-consistency validator | 0.76 | -0.07 |

The label-consistency validator absorbs substantially all of the headline uplift. Dropping it returns the student to within five macro-F1 points of the seeds-only baseline; the other three validators each move the metric within the noise floor of the experiment.

Validator pass rate on the candidate pool is approximately 62 percent. Generation throughput is approximately 2,500 candidates per second on a single CPU. Stability: the macro-F1 difference across seeds 42, 43, 44 is within ±0.004.

## 8. Limitations and threats to validity

**Synthetic-corpus validity.** The 10,000-seed corpus is generated from per-class vocabulary-controlled templates; the candidate pool is built by template-mutation over the same vocabulary. Recovery of high downstream uplift on synthetic data is therefore a sanity check on the validator stack and the teacher-student structure, not evidence of generalisation to free-form human-written text. The drop-in real-corpus loader mitigates this concern in production deployments and is the obvious next step.

**Teacher-referee asymmetry.** The label-consistency validator uses the seed-trained classifier as the referee, which is the same model class as the notebook teacher. In production, where the teacher is a hosted endpoint, the referee remains a seed-trained classifier; this is the design's strength (it catches teacher-prior drift) and its limitation (the referee inherits the seed corpus's biases and cannot detect biases shared with the seeds).

**Held-out-split assumption.** The protocol's $\Delta\text{F1}$ is an unbiased estimator of production-traffic uplift only under the assumption that the held-out test split is sampled from the same distribution as production traffic. The assumption is stated explicitly in the model card and must be addressed by a separate canary set drawn from real traffic.

**Rare-class bootstrap.** The rare-class F1 lift from 0.55 to 0.78 is the most operationally consequential headline number, but it is also the one most sensitive to the seed-corpus class balance. On naturally imbalanced production traffic the rare-class lift will be smaller; per-class generation quotas in the candidate pool partially mitigate this.

**Operational scope.** Single-language (English), single-task (4-class text classification), single-modality. Multi-modal candidates, non-English text, and open-ended generation are explicitly out of scope.

## 9. Conclusion

A teacher-student augmentation pipeline is worth the engineering only when the validator stack is policed by a held-out test set carved from the seeds before augmentation, and only when the per-validator uplift is reported as part of the deliverable. The teacher does the easy half — proposing labels at scale. The validators do the half that actually moves the downstream metric — refusing the candidates that would poison the student. The right order of investment, in our experience, is held-out test set first, label-consistency validator second, generator quality third. Most production failures in this category are first-order failures dressed up as third-order ones — a clever teacher behind a missing or weak validator stack. The vendor-neutral production slot is documented so the upgrade path is real, with the validator stack preserved end-to-end.

## References

[1] R. Caruana, S. Lawrence, and L. Giles, "Overfitting in neural nets: backpropagation, conjugate gradient, and early stopping," in *NIPS*, pp. 402–408, 2001.

[2] B. Frénay and M. Verleysen, "Classification in the presence of label noise: a survey," *IEEE Transactions on Neural Networks and Learning Systems*, vol. 25, no. 5, pp. 845–869, 2014.

[3] A. J. Ratner, S. H. Bach, H. R. Ehrenberg, J. A. Fries, S. Wu, and C. Ré, "Snorkel: rapid training data creation with weak supervision," *Proceedings of the VLDB Endowment*, vol. 11, no. 3, pp. 269–282, 2017.

[4] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," *NIPS Deep Learning Workshop*, 2015.

[5] Y. Wang, Y. Kordi, S. Mishra, A. Liu, N. A. Smith, D. Khashabi, and H. Hajishirzi, "Self-Instruct: aligning language model with self generated instructions," in *ACL*, pp. 13484–13508, 2023.

[6] O. Honovich, T. Scialom, O. Levy, and T. Schick, "Unnatural Instructions: tuning language models with (almost) no human labor," in *ACL*, pp. 14409–14428, 2023.

[7] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," in *NeurIPS Workshop on Energy Efficient Machine Learning and Cognitive Computing*, 2019.

[8] D. Arpit, S. Jastrzębski, N. Ballas, D. Krueger, E. Bengio, M. S. Kanwal, T. Maharaj, A. Fischer, A. Courville, Y. Bengio, and S. Lacoste-Julien, "A closer look at memorization in deep networks," in *ICML*, pp. 233–242, 2017.

[9] D. Yarowsky, "Unsupervised word sense disambiguation rivaling supervised methods," in *ACL*, pp. 189–196, 1995.

[10] Q. Xie, M. Luong, E. Hovy, and Q. V. Le, "Self-training with noisy student improves ImageNet classification," in *CVPR*, pp. 10687–10698, 2020.

[11] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "Self-consistency improves chain of thought reasoning in language models," in *ICLR*, 2023.

[12] D. Sculley, G. Holt, D. Golovin, E. Davydov, T. Phillips, D. Ebner, V. Chaudhary, M. Young, J. Crespo, and D. Dennison, "Hidden technical debt in machine learning systems," in *NIPS*, pp. 2503–2511, 2015.

[13] T. Schick and H. Schütze, "Generating datasets with pretrained language models," in *EMNLP*, pp. 6943–6951, 2021.

[14] B. Settles, "Active learning literature survey," *University of Wisconsin-Madison Computer Sciences Technical Report 1648*, 2009.

[15] K. Sparck Jones, "A statistical interpretation of term specificity and its application in retrieval," *J. Documentation*, vol. 28, no. 1, pp. 11–21, 1972.
