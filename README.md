# Scaled Dot-Product Self-Attention (Q/K/V) & Contextual NLP Benchmarks

Hands-on Natural Language Processing notebooks demonstrating why static word embeddings fail polysemy and negation, implementing **Scaled Dot-Product Self-Attention** from scratch, and benchmarking contextual attention classifiers in **PyTorch** and **TensorFlow/Keras**.

## Key Experiments & Verified Results

1. **Polysemy & Negation Disambiguation (`01_Scaled_Dot_Product_Self_Attention_From_Scratch.ipynb`)**:
   - Proves static lookup embeddings assign identical vectors (`cosine_similarity = 1.0000`) to `"bank"` across financial and river contexts, then shifts contextual representations via custom NumPy $Q, K, V$ projections (`softmax(QK^T / sqrt(d_k)) V`) with side-by-side attention heatmaps.
   - Leakage-safe PyTorch classification benchmark on negation-heavy customer reviews (`"helpful not slow"` vs. `"rude not helpful"`):
     - **Static Embedding + Mean Pooling**: `73.33%` Test Accuracy
     - **Token + Positional Embedding + Multi-Head Self-Attention**: **`86.67%` Test Accuracy** (`+13.34 pp`)
2. **Large-Scale IMDB Sentiment Benchmark (`02_IMDB_50K_Embedding_vs_Self_Attention.ipynb`)**:
   - Compares static global pooling against Keras Functional API `layers.Attention()` across **50,000 IMDB movie reviews** (`25,000` train / `25,000` test).
3. **NLP Text Normalization Pipeline (`03_SMS_Spam_NLP_Preprocessing.ipynb`)**:
   - Tokenization, stopword pruning, punctuation/noise stripping, and vectorization workflow for SMS Spam detection.

## Quick Start

```bash
pip install -r requirements.txt
```
