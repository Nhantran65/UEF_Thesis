# English-French Neural Machine Translation
**Bachelor Thesis Project - Translation Studies**

---

## 📋 Project Overview

This thesis investigates **Neural Machine Translation (NMT)** for English-French language pairs using a Transformer-based architecture. The project explores how modern deep learning approaches can support professional translators and improve translation automation.

### Research Objectives
- Build a Transformer-based English→French translation model
- Evaluate translation quality using standard MT metrics
- Compare different decoding strategies (Greedy vs Beam Search)
- Conduct comprehensive error analysis identifying translation patterns
- Assess the potential of NMT as a Computer-Aided Translation (CAT) tool

---

## 📊 Dataset

**Source**: [Tatoeba Project](http://tatoeba.org) via [ManyThings.org](http://www.manythings.org/anki/)

- **Total pairs**: 232,737 English-French sentence pairs
- **Subset used**: 30,000 pairs (for training efficiency)
- **Data split**: 90% train (27,000) / 10% test (3,000)
- **Quality**: Native speaker contributions + proofread sentences
- **License**: CC-BY 2.0 (France)
- **Date**: 2024-04-01

### Data Characteristics
- Short to medium-length sentences
- Conversational and simple grammatical structures
- Suitable for learning-based translation models
- Covers everyday vocabulary and common expressions

---

## 🏗️ Model Architecture

### Transformer Neural Network
- **Architecture**: Encoder-Decoder Transformer
- **Tokenizer**: T5Tokenizer (SentencePiece-based)
- **Vocabulary size**: 32,100 tokens
- **Model dimensions**:
  - Embedding size (d_model): 512
  - Attention heads: 8
  - Encoder layers: 3
  - Decoder layers: 3
  - Dropout: 0.1

### Key Components
1. **Sinusoidal Positional Encoding**: Captures word order information
2. **Multi-Head Self-Attention**: Learns contextual relationships
3. **Cross-Attention**: Aligns source and target languages
4. **Feed-Forward Networks**: Processes attended representations

---

## 🔧 Training Configuration

- **Max sequence length**: 50 tokens
- **Batch size**: 64
- **Epochs**: 15
- **Optimizer**: Adam (lr=1e-4)
- **Loss function**: Cross-Entropy (ignoring padding tokens)
- **Device**: CUDA (GPU) or CPU fallback
- **Training strategy**: Teacher forcing with causal masking

### Training Process
1. Load and normalize 30K sentence pairs
2. Tokenize using T5Tokenizer with padding/truncation
3. Train encoder-decoder with teacher forcing
4. Validate on held-out test set
5. Save best model checkpoint based on validation loss

---

## 📈 Evaluation Metrics

### 1. **BLEU (Bilingual Evaluation Understudy)**
- Measures n-gram overlap between prediction and reference
- Industry-standard for MT evaluation
- Score range: 0-100 (higher is better)

### 2. **chrF (Character n-gram F-score)**
- Character-level similarity metric
- More robust to morphological variations
- Score range: 0-100 (higher is better)

### 3. **METEOR (Metric for Evaluation of Translation with Explicit ORdering)**
- Considers synonyms, stemming, and word order
- Better correlation with human judgment
- Score range: 0-100 (higher is better)

---

## 🎯 Decoding Strategies

### Greedy Decoding
- Selects highest probability token at each step
- Fast and deterministic
- May produce suboptimal sequences

### Beam Search
- Maintains top-k candidates (beam size=4)
- Explores multiple translation paths
- Length penalty (α=0.7) prevents short outputs
- Better quality but slower

---

## 🔍 Error Analysis Framework

### 1. **Omission Errors** (54.5% of test set)
**Definition**: Missing content from reference translation - the most critical quality issue

**Detection heuristics**:
- Length ratio (predicted/reference) < 0.70
- Reference token coverage < 55%
- Combined criterion identifies severe content omissions

**Observed patterns**:
- Model frequently truncates translations prematurely
- Predictions are significantly shorter than references
- Content at the end of sentences often dropped entirely

**Root causes**:
- **Early stopping**: Model generates EOS token too early
- **Attention degradation**: Difficulty maintaining focus across longer sequences
- **Training data bias**: Dataset skewed toward shorter sentence pairs
- **Decoder limitations**: Insufficient capacity to encode full source semantics

**Impact**: This is the PRIMARY bottleneck for translation quality - over half of translations are incomplete

---

### 2. **Lexical Errors** (30.8% of test set)
**Definition**: Incorrect word choices or vocabulary mismatches - second major quality issue

**Detection heuristics**:
- Lexical overlap (Jaccard similarity) < 0.25
- Applied to predictions ≥3 tokens, references ≥4 tokens
- Excludes very short sentences to avoid false positives

**Observed patterns**:
- Synonyms used instead of exact reference words
- Related but incorrect vocabulary choices
- Awkward or unnatural word combinations
- Missing idioms and collocations

**Root causes**:
- **Limited vocabulary exposure**: Only 30K training pairs insufficient for broad coverage
- **Polysemy confusion**: Model struggles with words having multiple meanings
- **Context misunderstanding**: Wrong word sense selected for ambiguous terms
- **Rare word handling**: T5 tokenizer subword fallback doesn't preserve meaning

**Impact**: Reduces fluency and naturalness; translations are understandable but non-native

---

### 3. **Grammar Errors** (5.9% of test set)
**Definition**: Syntactic and morphological mistakes - LEAST common error type

**Detection patterns** (heuristic-based):
- **Pronoun-auxiliary mismatch**: "je m'ai" instead of "je me suis" (incorrect reflexive)
- **Gender-number disagreement**: "une livres" (singular determiner + plural noun)
- **Missing auxiliaries**: Past participles without "avoir"/"être" in passé composé
- **Low function word ratio**: Sentences ≥8 words with <15% function words (articles, prepositions)

**Observed patterns**:
- Relatively rare compared to omission and lexical errors
- Most common: missing articles and prepositions
- Verb conjugation generally correct for common verbs
- Gender agreement mostly preserved

**Root causes**:
- **French morphological complexity**: Especially verb conjugation paradigms
- **Agreement propagation**: Gender/number must propagate across phrases
- **Function word omission**: Related to overall omission problem
- **Subword tokenization**: May break morphological boundaries

**Impact**: Low rate (5.9%) suggests the Transformer successfully learned basic French grammar despite limited data - an encouraging finding

---

## 📁 Project Structure

```
Quynh_Thesis/
├── README.md                    # This file
├── _about.txt                   # Dataset documentation
├── fra.txt                      # 232K EN-FR sentence pairs
├── data/                        # (Optional) processed data folder
├── explore/                     # (Optional) exploratory notebooks
└── model/
    ├── train.ipynb              # Complete training pipeline
    ├── best_translation_transformer.pt  # Saved model weights
    └── error_analysis_report.csv        # Detailed error breakdown
```

---

## 🚀 Getting Started

### Prerequisites
```bash
# Python 3.8+
pip install torch transformers sentencepiece
pip install pandas numpy scikit-learn
pip install sacrebleu nltk tqdm
```

### Quick Start
1. **Open Jupyter Notebook**:
   ```bash
   jupyter notebook model/train.ipynb
   ```

2. **Run cells sequentially**:
   - Cell 1: Install dependencies & imports
   - Cell 2-4: Load and preprocess data
   - Cell 5-6: Setup tokenizer
   - Cell 7-9: Define model architecture
   - Cell 10-11: Train model (15 epochs, ~20 min on GPU)
   - Cell 12+: Evaluate, decode, and analyze errors

3. **Generate predictions**:
   ```python
   # Example usage after training
   decode_greedy(model, "I love learning languages")
   # Output: "j'aime apprendre les langues"
   ```

---

## 📊 Actual Results

### Metric Performance
**Experimental results on 3,000 test samples (30K training pairs, 15 epochs):**

| Metric | Greedy Decoding | Beam Search (k=4) | Improvement |
|--------|----------------|-------------------|-------------|
| **BLEU**   | 11.25  | 11.83  | +0.58 pts (+5.2%) |
| **chrF**   | 30.75  | 31.04  | +0.29 pts (+0.9%) |
| **METEOR** | 27.34  | 28.02  | +0.68 pts (+2.5%) |

**Key observations:**
- Beam search provides consistent but modest improvements across all metrics
- BLEU scores are relatively low, indicating challenges with exact n-gram matching
- chrF and METEOR scores are higher, suggesting better character-level and semantic alignment
- Results reflect the difficulty of translation quality with limited training data (30K pairs)

### Error Distribution (Actual Test Results)
**Based on automated error detection on 3,000 test predictions:**

- **Omission errors**: **54.5%** of test set
  - Most critical issue: model frequently produces incomplete translations
  - Often truncates or skips significant portions of source content
  - Particularly problematic for longer sentences

- **Lexical errors**: **30.8%** of test set
  - Incorrect word choices and vocabulary mismatches
  - Second most common error type
  - Indicates vocabulary coverage gaps from limited training data

- **Grammar errors**: **5.9%** of test set
  - Least common among detected error types
  - Includes verb conjugation, gender/number agreement issues
  - Model learned basic French grammar patterns reasonably well

**Note:** Error categories may overlap; a single translation can have multiple error types. The high omission rate is the primary quality bottleneck requiring attention.

---

## 💡 Key Findings for Thesis

### Technical Insights
1. **Modest absolute performance**: BLEU ~11, METEOR ~27-28 indicates significant room for improvement
   - Results are typical for small-scale NMT models with limited data
   - Establishes baseline for future enhancement strategies

2. **Beam search effectiveness**: Consistent but modest improvements (+0.6 BLEU, +0.7 METEOR)
   - Confirms beam search value for translation quality
   - Diminishing returns suggest decoding alone cannot fix fundamental model limitations

3. **Omission as critical bottleneck**: 54.5% error rate dominates all quality issues
   - Much higher than lexical (30.8%) or grammar (5.9%) errors
   - Indicates need for length penalty tuning, coverage mechanisms, or architectural changes

4. **Grammar learning success**: Only 5.9% grammar errors is surprisingly good
   - Transformer effectively learned French morphology from limited data
   - Self-attention successfully captures syntactic dependencies

### Linguistic Insights
1. **Completeness challenge**: Model systematically undertranslates
   - May be learning "brevity bias" from training data
   - Difficulty maintaining semantic completeness for full sentences

2. **Vocabulary limitations**: 30.8% lexical errors reveal coverage gaps
   - 30K training pairs insufficient for comprehensive French vocabulary
   - Common words handled well; rare/domain-specific words problematic

3. **Morphology preservation**: French agreement and conjugation mostly intact
   - Gender/number agreement learned effectively
   - Common verb forms correctly generated

4. **Length-quality correlation**: Shorter references translated better than longer ones
   - Attention mechanism struggles with extended context
   - Suggests max_len=50 may be constraining factor

### Translation Industry Perspective
1. **Post-editing requirement**: 54.5% omission rate means EXTENSIVE human revision needed
   - Not ready for production use without supervision
   - Could serve as rough draft for professional translators

2. **Quality spectrum insight**: 
   - Short, simple sentences: Usable quality
   - Medium/long sentences: High omission risk, requires verification
   - Specialized vocabulary: Lexical errors require expert review

3. **CAT tool potential**: Limited in current state
   - Grammar assistance: Strong (5.9% error rate)
   - Vocabulary suggestions: Moderate (30.8% error rate)  
   - Completeness checking: Weak (54.5% error rate)

4. **Improvement priorities for practical deployment**:
   - **Priority 1**: Address omission problem (coverage mechanisms, length rewards)
   - **Priority 2**: Expand training data for vocabulary coverage
   - **Priority 3**: Fine-tune for specific domains

5. **Human-in-the-loop necessity**: Essential at ALL stages
   - Initial draft generation: Model helps with structure
   - Content verification: Human ensures completeness
   - Quality assurance: Human validates meaning and fluency

### Research Contribution Value
1. **Quantified error taxonomy**: Provides concrete breakdown for future research
2. **Omission discovery**: Identifies primary bottleneck often overlooked in metric-only evaluation
3. **Grammar success**: Demonstrates Transformer effectiveness even with limited data
4. **Practical assessment**: Realistic evaluation of NMT readiness for translation workflows

---

## 🎓 Thesis Contributions

1. **Implemented end-to-end NMT pipeline** for English-French translation
2. **Comparative evaluation** of decoding strategies with 3 standard metrics
3. **Novel error taxonomy** with automated detection heuristics
4. **Practical assessment** of NMT for professional translation workflows
5. **Reproducible codebase** for future research extensions

---

## 🔮 Future Work

### Short-term Improvements
- [ ] Increase training data to 100K+ pairs
- [ ] Add back-translation data augmentation
- [ ] Fine-tune pre-trained models (mBART, mT5)
- [ ] Implement attention visualization

### Advanced Extensions
- [ ] Domain adaptation (legal, medical, technical translation)
- [ ] Multilingual translation (EN → FR/ES/DE)
- [ ] Interactive post-editing interface
- [ ] Integration with translation memory (TMX format)
- [ ] Quality estimation without references

---

## 📚 References

### Key Papers
1. Vaswani et al. (2017). "Attention Is All You Need" - Original Transformer paper
2. Bahdanau et al. (2015). "Neural Machine Translation by Jointly Learning to Align and Translate"
3. Sutskever et al. (2014). "Sequence to Sequence Learning with Neural Networks"

### Evaluation Resources
- **BLEU**: Papineni et al. (2002)
- **METEOR**: Banerjee & Lavie (2005)
- **chrF**: Popović (2015)

### Datasets
- Tatoeba Project: https://tatoeba.org
- ManyThings Bilingual Pairs: http://www.manythings.org/anki/

---

## 👩‍🎓 Author

**Quỳnh** - Bachelor Thesis in Translation Studies

**Supervisor**: Lecturer Hoang

**Institution**: UEF

**Year**: 2025-2026

---

## 📄 License

- **Code**: MIT License (free to use and modify)
- **Data**: CC-BY 2.0 (France) - Attribution to Tatoeba.org and ManyThings.org required

---

## 🙏 Acknowledgments

- **Tatoeba Project** contributors for creating high-quality bilingual data
- **Charles Kelly (ManyThings.org)** for curated Anki datasets
- **Hugging Face Transformers** for tokenizer and model utilities
- **Open-source community** for PyTorch, sacrebleu, and NLTK

---

**Last Updated**: December 2025
