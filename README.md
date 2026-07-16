![logo_ironhack_blue](https://user-images.githubusercontent.com/23629340/40541063-a07a0a8a-601a-11e8-91b5-2f13e4e6b441.png)

# Automated Customer Reviews — NLP Business Case

*Authors: Andre, Soledad, and Benay*

An end-to-end NLP pipeline that turns raw Amazon product reviews into three things a marketing/insights team can use: a **sentiment classifier**, a **product-category clustering model**, and **AI-generated recommendation articles** — all served together in an interactive Gradio app.

---

## 1. Project Overview

Product feedback is scattered across platforms and grows faster than any team can read manually. This project automates that reading with three tasks that turn raw reviews into structured insight:

| Task | What it does | Approach |
|---|---|---|
| **1. Product Category Clustering** | Groups hundreds of messy product/category strings into 4 meaningful meta-categories | TF-IDF (RAKE-assisted keyword extraction) + PCA + K-Means baseline vs. MiniLM sentence embeddings + PCA + K-Means, categories auto-named via LLM |
| **2. Review Classification** | Labels each review Positive / Negative / Neutral | Fine-tuned transformers: DistilBERT (baseline) → RoBERTa → RoBERTa + class weights |
| **3. Review Summarization** | Generates a blog-style recommendation article per category (top products, complaints, worst product) | Map-reduce pipeline over OpenAI's `gpt-4o-mini` |

The three components are deployed together in a 3-tab Gradio web app.

---

## 2. Repository Structure

```
.
├── Project_NLP_Sections_0_1_2.ipynb   # Data loading, EDA, cleaning, merging, sentiment-label mapping
├── Project_NLP_Sections_3_to_7.ipynb  # Clustering, classification, summarization, deployment, results
├── project_nlp_business_case_automated_customers_reviews.pptx  # Slide presentation
├── README.md                          # This file
└── report.pdf                         # Written report (approach, results, analysis)
```

Both notebooks are meant to be run **in order** — Sections 0–2 produce the cleaned/balanced dataset that Sections 3–7 read as their starting point.

---

## 3. Datasets

Two very different Amazon review datasets were combined:

| | Primary — Datafiniti | Secondary — McAuley/UCSD |
|---|---|---|
| Reviews | 68k | 3.29M (sampled) |
| Catalog | 92 ID'd products, full name/brand/category | 34 product categories, ASIN + generic label only |
| Rating skew | 92% rated 4–5★ | 81% rated 4–5★ |
| Median review length | 25 words | 19 words |

- **Primary**: [Datafiniti Consumer Reviews of Amazon Products](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products/data), downloaded via `kagglehub`. Rich product catalog (name, brand, manufacturer, categories) but only 68k reviews, heavily skewed positive.
- **Secondary**: [McAuley Amazon Reviews 2023](https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews), streamed via the Hugging Face `datasets` library. Lean review-first schema (no product name/brand/category hierarchy), used mainly to top up under-represented star ratings.

**Cleaning & balancing** (Section 2):
1. Dropped reviews with missing text/rating and reviews under 10 words, and removed duplicates — Primary: 68k → 41k, Secondary: 3.29M → 2.43M.
2. Aligned both datasets to a common schema; the secondary dataset donated reviews to top up under-represented ratings — 5 ratings × 35,000 reviews = 175,000 observations.
3. Mapped star ratings to sentiment: 1–2★ → Negative, 3★ → Neutral, 4–5★ → Positive, giving a 40% / 20% / 40% Negative/Neutral/Positive split.

Final merged dataset: **175,000 rows × 10 features** (`asin`, `rating`, `title`, `text`, `verified_purchase`, `helpful_vote`, `user_id`, `timestamp`, `review_len_words`, `sentiment`), split **stratified 80/20 by sentiment → 140k train / 35k test**, same class balance in both.

Neither raw dataset is stored in this repo — both are downloaded fresh by running Section 0 of the first notebook (a free Kaggle account is required for `kagglehub`).

---

## 4. How to Run

### 4.1 Environment

Developed and tested on **Google Colab** (GPU runtime recommended for Sections 4–5). To run locally, use Python 3.10+ and install:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn \
    torch transformers datasets kagglehub \
    umap-learn openpyxl gradio "openai>=1.54,<2" tiktoken \
    yake rake-nltk nltk
```

You will also need:
- A **Kaggle API token** (for `kagglehub` to download the primary dataset).
- An **OpenAI API key** (for Section 5 summarization, `gpt-4o-mini`), supplied via `google.colab.userdata` (Colab's Secrets manager) or an environment variable when running outside Colab.

### 4.2 Run order

1. **`Project_NLP_Sections_0_1_2.ipynb`**
   - Section 0: downloads both datasets, inspects columns.
   - Section 1: EDA — rating distributions, data quality checks.
   - Section 2: text cleaning, class balancing, merging, sentiment-label mapping.
   - Output: cleaned/merged dataset (shared input for Sections 3 and 4).

2. **`Project_NLP_Sections_3_to_7.ipynb`**
   - Section 3: builds the product-clustering dataset; runs a TF-IDF + PCA + K-Means baseline (refined with RAKE-assisted keyword filtering) against a MiniLM sentence-embedding + PCA + K-Means approach (k=4), names clusters with an LLM, exports `df_prim_cluster.csv`.
   - Section 4: trains/evaluates DistilBERT → RoBERTa → RoBERTa + class weights on the sentiment task; saves the best model to `./saved_models/roberta_weighted_sentiment/`.
   - Section 5: map-reduce summarization over `gpt-4o-mini`; writes `summary_articles.json` (one article per cluster), with a checkpoint file for safe resuming.
   - Section 6: loads all three outputs above and launches a 3-tab **Gradio** app (classifier / category browser / recommendation articles).
   - Section 7: consolidated results, discussion, limitations, and future work.

### 4.3 Reproducing the deployed app only

If the models/artifacts already exist (`df_prim_cluster.csv`, `saved_models/roberta_weighted_sentiment/`, `summary_articles.json`), you can skip straight to Section 6 and run its cells to relaunch the app without retraining anything.

> **Hosting status**: the app currently launches with `app.launch(share=True)`, which gives a temporary public URL. **Permanent public hosting (e.g. via Hugging Face Spaces) is planned but not yet complete.**

---

## 5. Results Summary

### Product Category Clustering

MiniLM sentence embeddings + K-Means (k=4) were selected over the TF-IDF baseline: sentence embeddings capture product *meaning* rather than shared keywords, giving tight, clearly-separated clusters (silhouette score **0.65**) with clean visual separation, versus the baseline which grouped by surface word overlap.

| Cluster | Meta-Category | Reviews | Example products |
|---|---|---|---|
| 0 | Portable Touchscreen Computing Devices | 15,717 | iPad, Galaxy Tab, Fire Tablet |
| 1 | Media Streaming Devices | 5,070 | Roku, Fire TV, Apple TV, Chromecast |
| 2 | Digital Reading Devices & Accessories | 6,237 | Kindle, Nook, Kobo |
| 3 | Home Automation Devices | 7,635 | Echo, Google Home, Hue, Nest, Ring |

### Review Classification

All three models were fine-tuned on the same 140k-review balanced training set and evaluated on the same held-out 35k-review test set.

| Model | Accuracy | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---|---|---|
| DistilBERT (baseline) | 77.86% | 0.825 | 0.475 | 0.872 |
| RoBERTa | 78.93% | 0.834 | 0.496 | 0.880 |
| **RoBERTa + class weights (selected)** | 77.23% | 0.799 | **0.543** | 0.882 |

RoBERTa + class weights was selected as the final model: penalizing Neutral misclassification more heavily during training trades a small amount of overall accuracy for a substantially more balanced classifier — Neutral recall jumps from 47% to 63%, addressing the class every model finds hardest. Most remaining errors are Neutral reviews leaking into Positive/Negative, which reflects the genuinely mixed praise/complaint language of 3-star reviews rather than a model weakness.

### Review Summarization

A map-reduce pipeline over OpenAI's `gpt-4o-mini` turns each cluster's thousands of reviews into one structured blog-style article (Top 3 products with key differences, Top complaints per product, Product to avoid, and a conclusion), saved to `summary_articles.json` and rendered live in the Gradio app. Articles run to roughly 3,000 characters, stay grounded in real review content, and are Markdown-formatted and ready to publish as-is.

See **`report.pdf`** for the full write-up (approach, detailed results, limitations, and future work).

---

## 6. Deliverables Checklist

- [x] Source code — two structured, sectioned notebooks
- [x] README (this file)
- [x] PDF report — `report.pdf`
- [x] PPT presentation — `project_nlp_business_case_automated_customers_reviews.pptx`
- [x] Deployed model — Gradio app (Section 6), shareable link generated at runtime
- [ ] Permanent public hosting (bonus) — planned next step via Hugging Face Spaces, not yet published

---

## 7. Limitations & Future Work

**Limitations**
- The secondary dataset lacks product name, brand, and detailed category, which limited deeper cross-dataset analysis to the primary dataset.
- Balancing was performed at the star-rating level, not the final 3-class sentiment level, so Neutral remains under-represented relative to Positive/Negative after the sentiment mapping is applied.
- Neutral reviews are intrinsically ambiguous — 3-star reviews genuinely mix praise and complaint — which caps achievable Neutral F1 regardless of model choice.

**Future Work**
- Balance training data at the **sentiment-class level** (not just star rating), or gather more genuine Neutral examples; consider reframing Neutral as an ordinal target.
- Explore other models/techniques aimed directly at the Neutral-vs-Positive/Negative confusion.
- Move to **hierarchical or higher-k clustering** to surface sub-categories (e.g. accessories vs. devices) beneath the current 4 top-level categories.
- Fine-tune the summarization model on domain-specific review data, and experiment with different transformer backbones for the classifier.
- Complete **permanent public hosting** of the Gradio app (e.g. Hugging Face Spaces).
