# HateMirage
## Beyond Hate Detection: Identifying Targets, Interpreting Intent, and Understanding Implications

**ICON 2026 Shared Task | TokenX**

<p align="center">
  <strong>From identifying who is targeted to understanding why a statement is harmful.</strong>
</p>

---

## Research Perspective

Harmful online content is not always explicit. A comment may attack a community indirectly, conceal its intent behind sarcasm, or communicate harmful implications without using recognizably offensive vocabulary.

Recognizing such content therefore requires more than identifying isolated keywords. It requires examining the entities being targeted, the communicative intent behind a statement, and the potential implications of its language.

**HateMirage** explores this broader perspective through two complementary tasks in the ICON 2026 shared task.

Developed by **TokenX**, the system combines multilingual transformer representations, sequence-to-sequence generation, token-level target extraction, and semantic candidate selection.

Rather than treating harmful-content analysis as a single prediction problem, the implementation separates target identification from intent and implication generation.

---

## 01. The Two Dimensions of Analysis

The shared task is approached through two distinct prediction objectives.

### Task A | Target Identification

**Question: Who or what is being targeted?**

Given an online comment, the system identifies the entity, group, or community being attacked or discussed negatively.

The task is approached as a target extraction problem. The system predicts target-related token spans and reconstructs the corresponding text from the original comment.

The implementation explores:

- XLM-RoBERTa-based token classification.
- Multilingual BERT-based token classification.
- mT5-based target generation.
- Character-level confidence decoding.
- Semantic normalization through canonical target matching.
- Candidate aggregation using multilingual sentence embeddings.

### Task B | Intent and Implication Generation

**Question: What is the statement trying to communicate, and what could it imply?**

This task requires generating two complementary descriptions:

| Prediction field | Purpose |
|---|---|
| Intent | Describes the communicative purpose of the comment. |
| Implication | Describes the possible negative interpretation, consequence, or social implication of the statement. |

The implementation investigates both independent generation and joint generation strategies using multilingual sequence-to-sequence models.

This separation allows the system to represent the difference between what a comment attempts to communicate and what its message may imply.

---

## 02. System Architecture

The implementation follows a multi-model architecture in which different pretrained models address different aspects of the prediction problem.

```text
                    INPUT COMMENT
                          |
              +-----------+-----------+
              |                       |
              v                       v
          TASK A                  TASK B
     Target Identification   Intent & Implication
              |                       |
       +------+------+          +-----+------+
       |      |      |          |            |
       v      v      v          v            v
      XLM-R  mBERT  mT5      mT5-small    mT5-base
       |      |      |       Separate     Joint
       |      |      |       generation  generation
       +------+------+          +-------+----+
              |                         |
              v                         v
       Target Candidate          Text Candidate
          Generation                Generation
              |                         |
              v                         v
       Confidence Decoding       Semantic Comparison
              |                         |
              v                         v
       Canonical Target           SBERT Medoid
          Matching                 Selection
              |                         |
              v                         v
       Final Target Output     Intent + Implication
```

The two tasks use different output representations and therefore require different modelling and post-processing strategies.

---

## 03. Model Configurations

### 3.1 Task A: Multilingual Target Extraction

Three model configurations form the principal Task A candidate pool.

| Model | Architecture | Role |
|---|---|---|
| XLM-RoBERTa-base | Token classification | Contextual target-span identification |
| mBERT | Token classification | Multilingual target-span identification |
| mT5-small | Sequence-to-sequence | Direct target generation |

The token-classification models use a three-label BIO-style representation:

- `O`: Outside the target span.
- `B-TARGET`: Beginning of a target span.
- `I-TARGET`: Inside a target span.

The implementation aligns annotated target expressions with character offsets and tokenizer offsets to construct token-level supervision.

**Span alignment** includes exact matching, component matching, fuzzy matching, and stem-based matching. This allows target annotations to be aligned with their corresponding text spans even when surface forms differ.

The predicted token probabilities are converted into character-level confidence scores. A confidence-based decoder then reconstructs target expressions from the original comment.

### 3.2 Task B: Structured Intent and Implication Generation

Task B uses multilingual sequence-to-sequence architectures.

| Model | Configuration | Generation strategy |
|---|---|---|
| mT5-small | Separate generation | Intent and implication predicted independently |
| mT5-small | Joint generation | Both fields generated together |
| mT5-base | Joint generation | Larger encoder-decoder configuration |

Task-specific prompts distinguish the generation objectives:

- Target identification prompt.
- Intent generation prompt.
- Implication generation prompt.
- Joint intent-and-implication prompt.

The separate-generation configuration allows each output to be optimized independently, whereas joint generation explores whether a shared decoding process can capture relationships between intent and implication.

---

## 04. Beyond Individual Predictions: Semantic Selection

A central component of HateMirage is the use of semantic information to refine predictions produced by multiple models.

### 4.1 Canonical Target Matching

Target predictions may differ in wording even when they refer to the same entity or community.

To reduce such variation, the implementation constructs a canonical target vocabulary from frequently occurring training labels.

Predicted targets are encoded using:

`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`

The predicted representation is compared against canonical target representations using cosine similarity. When the similarity satisfies the configured threshold, the prediction is mapped to the corresponding canonical target.

This procedure is referred to as **semantic snapping** in the implementation.

### 4.2 Medoid-Based Candidate Selection

For Task A, candidate targets are generated by XLM-R, mBERT, and mT5-small. Rather than simply choosing one model or relying exclusively on majority voting, the implementation applies multilingual sentence embeddings to select a representative candidate.

The medoid is the candidate with the highest aggregate semantic similarity to the other candidates.

For Task B, candidate intent and implication descriptions are generated by multiple mT5 configurations. A separate medoid selection process is applied to each field.

This provides a semantic aggregation strategy for combining outputs that may differ lexically but convey similar meanings.

---

## 05. Final Submission Systems

Two submission configurations are prepared for each task.

| Task | Model 1 | Model 2 |
|---|---|---|
| Task A | XLM-R + mBERT + mT5-small, followed by semantic medoid selection and target normalization | XLM-R + semantic target normalization |
| Task B | Medoid selection over separate and joint mT5 generation candidates | mT5-small with separate intent and implication generation |

The configurations reflect two complementary system-design choices:

- **Model 1:** Combine predictions from multiple architectures to obtain a semantically representative output.
- **Model 2:** Use a more direct model configuration as an alternative submission.

This distinction makes it possible to compare a candidate-aggregation approach with a more compact model-based approach.

---

## 06. Experimental Setup

### Dataset organization

The notebook processes the following data splits:

| Split | Number of instances | Usage |
|---|---:|---|
| Training | 3,171 | Initial model development |
| Labelled validation | 453 | Additional training data for final model fitting |
| Test | 906 | Final prediction generation |

The notebook combines the training and labelled validation data for final model fitting, resulting in **3,624 training instances** before field-specific exclusion of missing labels.

An additional internal validation evaluation is reported on 452 instances.

### Training environment

The recorded execution environment includes:

| Component | Configuration |
|---|---|
| GPU | NVIDIA Tesla T4 |
| GPU memory | 14.84 GB |
| PyTorch | 2.5.1+cu118 |
| Transformers | 4.55.4 |
| Maximum input length | 147 tokens |
| Final decoding beams | 4 |
| Random seed | 42 |
| Sentence embedding model | paraphrase-multilingual-mpnet-base-v2 |

The implementation also includes gradient accumulation, learning-rate scheduling, gradient clipping, mixed-precision encoder inference, checkpoint reuse, prediction caching, and adaptive batch-size reduction when GPU memory is insufficient.

---

## 07. Internal Validation Results

The notebook evaluates the candidate systems using semantic similarity, ROUGE-L, exact matching, token-level precision and recall, and character similarity.

The combined score used in the notebook is:

\[
\text{Combined} =
\frac{\text{SBERT Similarity}+\text{ROUGE-L}}{2}
\]

### Task A: Target Identification

<text color="secondary" size="xs" weight="medium">INTERNAL VALIDATION · n = 452</text>

| Configuration | SBERT | ROUGE-L | Combined |
|---|---:|---:|---:|
| **Model 1: Vote + Snap** | **0.7538** | **0.5952** | **0.6745** |
| Model 2: XLM-R + Snap | 0.7484 | 0.5791 | 0.6637 |
| XLM-R | 0.7484 | 0.5791 | 0.6637 |
| mBERT | 0.7347 | 0.5742 | 0.6544 |
| mT5-small | 0.7077 | 0.5286 | 0.6182 |

The multi-model candidate-selection strategy obtains the highest combined internal validation score among the listed Task A configurations.

### Task B: Intent and Implication Generation

<text color="secondary" size="xs" weight="medium">INTERNAL VALIDATION · n = 452</text>

| Configuration | Intent Combined | Implication Combined | Overall |
|---|---:|---:|---:|
| **Model 1: Medoid** | **0.5735** | 0.4833 | **0.5284** |
| Model 2: mT5-small Separate | 0.5621 | **0.4890** | 0.5255 |
| mT5-base Joint | 0.5729 | 0.4779 | 0.5254 |
| mT5-small Joint | 0.5603 | 0.4705 | 0.5154 |

The Task B overall score is calculated as the average of the intent and implication combined scores.

The results show that candidate aggregation provides the highest overall internal validation score, while separate mT5-small generation achieves the highest implication-specific combined score among the listed configurations.

**Result interpretation:** These are notebook-generated internal validation metrics. They are not official competition leaderboard scores.

---

## 08. Prediction Quality and Evaluation

The evaluation procedure considers several complementary dimensions:

| Metric | What it measures |
|---|---|
| SBERT cosine similarity | Semantic similarity between reference and generated text |
| ROUGE-L | Longest common subsequence overlap |
| Exact match | Normalized exact agreement |
| Token precision | Proportion of predicted tokens matching the reference |
| Token recall | Proportion of reference tokens recovered |
| Token F1 | Harmonic mean of token precision and recall |
| Character similarity | Character-level sequence similarity |

For Task A, the evaluation focuses on target-expression similarity. For Task B, intent and implication are evaluated independently before their combined score is averaged.

This distinction is important because target identification is primarily an extraction problem, whereas intent and implication are open-ended generation problems.

---

## 09. Repository Structure

```text
HateMirage-at-ICON-2026/
│
├── README.md
│
└── HateMirage.ipynb
```

| File | Description |
|---|---|
| `HateMirage.ipynb` | Main experimental implementation, including data preparation, target-span alignment, model training, sequence generation, semantic normalization, medoid selection, validation evaluation, and submission creation. |
| `README.md` | Research overview, system methodology, experimental results, and reproduction instructions. |

The notebook is the principal implementation artifact for the submitted systems.

---

## 10. Reproducing the Experiments

### Requirements

The notebook uses the following principal libraries:

- Python
- PyTorch
- Transformers
- Sentence Transformers
- NumPy
- Pandas
- scikit-learn

### Execution workflow

1. Clone the repository.
2. Open `HateMirage.ipynb` in Jupyter Notebook or Google Colab.
3. Install the required dependencies.
4. Obtain the official training, validation, and test files through the shared-task platform.
5. Update the dataset paths in the notebook.
6. Configure the output directories.
7. Execute the notebook sequentially.
8. Review the generated validation metrics and prediction files.
9. Inspect the final submission files before uploading them to the competition platform.

The original notebook contains local file paths. These must be replaced with paths appropriate to the execution environment.

The training and validation datasets are not redistributed through this repository. Access and use should follow the shared-task organizers' data policies.

---

## 11. Research Observations

The HateMirage experiments explore several important aspects of structured harmful-content analysis.

**Target extraction is not simply text classification.** Recovering the actual target expression requires aligning annotations with token boundaries and reconstructing spans from contextual predictions.

**Semantic normalization can reduce lexical inconsistency.** Different models may produce different surface forms for the same target. Canonical target matching provides a mechanism for consolidating such outputs.

**Intent and implication are related but distinct.** A statement's communicative purpose does not necessarily describe its wider social implication. Treating them as separate generation fields preserves this distinction.

**Model diversity can support candidate selection.** Combining encoder-based extraction and sequence-to-sequence generation introduces different prediction perspectives, while multilingual sentence embeddings provide a common representation for candidate comparison.

These observations motivate a modular approach in which extraction, generation, and semantic post-processing are treated as complementary components.

---

## 12. Acknowledgements

We acknowledge the ICON 2026 organizers and the HateMirage shared-task organizers for providing the research framework, annotated data, and evaluation infrastructure.

We also acknowledge the open-source contributors behind PyTorch, Hugging Face Transformers, Sentence Transformers, XLM-RoBERTa, multilingual BERT, and mT5.

---

## 13. References and Resources

- [HateMirage Shared Task: CodaBench](https://www.codabench.org/competitions/17783/)
- [ICON 2026](https://www.icon2026.in/)
- [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)
- [Multilingual BERT](https://huggingface.co/google-bert/bert-base-multilingual-cased)
- [mT5](https://huggingface.co/google/mt5-small)
- [Multilingual MPNet Sentence Embeddings](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2)

---

## Citation

For academic reference to this implementation, cite the corresponding HateMirage shared-task system description paper when its final bibliographic details are available.

---

<p align="center">
  <strong>HateMirage | TokenX</strong><br>
  <em>Understanding not only what is said, but who is targeted, what is intended, and what is implied.</em>
</p>
