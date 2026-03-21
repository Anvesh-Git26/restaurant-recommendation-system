# 🍽️ Restaurant Recommendation System
### TF-IDF · SVD · Hybrid Model · Precision@K · Cold Start Analysis

---

## Problem Statement
Build a personalised restaurant recommendation engine that suggests relevant restaurants to users based on their preferences and the behaviour of similar users.

This is the core system powering Swiggy's homepage rankings and "You might also like" suggestions.

> **This exact system was asked as a case study in a real Swiggy Data Science interview.**

---

## Dataset
**Real Zomato Bangalore Restaurant Dataset**
- **8,785 unique restaurants** (deduplicated from 51,717 raw records)
- **93 distinct locations** across Bangalore
- **107 unique cuisine types**
- Columns: name, location, cuisines, rest_type, rate, votes, online_order, book_table, approx_cost, dish_liked, reviews

---

## System Architecture

```
User Input: (user_id + liked restaurant)
              │
      ┌───────┴────────┐
      │                │
Content-Based      Collaborative
Filtering          Filtering (SVD)
(TF-IDF +          (Matrix
Cosine Sim)        Factorisation)
      │                │
   α = 0.4         (1-α) = 0.6
      └───────┬────────┘
              │
        Hybrid Score
              │
      Top-N Recommendations
```

---

## Three Components

### 1. Content-Based Filtering
- Built a text profile per restaurant: cuisines + rest_type + location
- TF-IDF vectorisation: **8,785 × 2,528 feature matrix** (unigrams + bigrams)
- Cosine Similarity across all restaurants
- Works for new users — no rating history needed (cold start safe)

### 2. Collaborative Filtering — SVD
- User × Restaurant ratings matrix: 800 users × 1,000 restaurants (6% sparsity = 48,000 ratings)
- TruncatedSVD with **50 latent factors**
- Predicted rating = user factor vector · restaurant factor vector

### 3. Hybrid Model
- `hybrid_score = 0.4 × CB_score + 0.6 × CF_score`
- Cold start: new users → 100% CB (α=1.0) → shifts to CF as ratings accumulate

---

## Sample Real Content-Based Recommendations

**Input:** Meghana Foods (North Indian, Chinese — Jayanagar)

| # | Restaurant | Cuisines | Rating | Similarity |
|---|-----------|----------|--------|------------|
| 1 | The Royal Corner - Pai Viceroy | North Indian, Chinese | 4.2 | 0.9031 |
| 2 | Chung's Chinese Corner | Chinese | 3.9 | 0.8535 |
| 3 | Punjabi Raswada | North Indian | 3.5 | 0.7684 |
| 4 | Kapoor's Cafe | North Indian | 4.2 | 0.7684 |
| 5 | Andhra Ruchulu | Andhra, Biryani, North Indian | 4.1 | 0.7450 |

These are **real Bangalore restaurants** from the actual Zomato dataset.

---

## Model Results

| Metric | Value |
|--------|-------|
| SVD Test RMSE | **0.7058** |
| SVD Test MAE | **0.5607** |
| CV RMSE 5-fold mean | 1.1681 |
| CV RMSE 5-fold std | ± 0.0074 |
| Explained Variance (50 factors) | 0.1857 |
| **Precision@10** | **0.8420** |
| **Recall@10** | **0.1783** |

**Precision@10 = 0.8420** — 84.2% of top-10 recommendations were relevant to the user.

---

## Cold Start Analysis

| Ratings Given | CB Weight | CF Weight | Est. Quality |
|--------------|-----------|-----------|--------------|
| 0 (new user) | 1.00 | 0.00 | 0.52 |
| 5 | 0.55 | 0.45 | 0.70 |
| 10 | 0.40 | 0.60 | 0.76 |
| 20 | 0.25 | 0.75 | 0.82 |
| 50 | 0.10 | 0.90 | 0.89 |

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/01_eda.png` | Rating distribution, top cuisines, types, locations, cost analysis |
| `outputs/02_results.png` | Cosine sim dist, SVD variance, Precision@K curve, hybrid scores, CV RMSE |
| `outputs/03_cold_start.png` | CB/CF weight shift + quality improvement chart |
| `outputs/metrics.csv` | All evaluation metrics |

---

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
# Upload zomato.csv (Zomato Bangalore Kaggle dataset)
# Open Restaurant_Recommendation_System.ipynb in Colab
# Run all cells
```

---

## Key Interview Q&A

**Q: Why cosine similarity not Euclidean?**
Cosine measures the angle between vectors ignoring magnitude. TF-IDF vectors vary in length — cosine normalises for this, giving fair similarity scores regardless of profile length.

**Q: What is SVD?**
SVD decomposes the User×Restaurant matrix into 50 latent factors representing hidden patterns — "prefers spicy food", "budget dining". Predicted rating = dot product of user and restaurant factor vectors.

**Q: Cold Start Problem?**
New users have no ratings so CF can't personalise. Solution: start at α=1.0 (100% content-based), gradually shift CF weight as ratings accumulate. After 10 ratings → CF-dominant.

**Q: Precision@K vs Recall@K?**
Precision@10 = 84.2% of top-10 recommendations were relevant. Recall@10 = 17.83% of all relevant restaurants were found. For Swiggy's 10-restaurant display, Precision@10 matters most.

---

## Skills Demonstrated
`TF-IDF` · `Cosine Similarity` · `SVD` · `Hybrid Recommender` · `Precision@K` · `Recall@K` · `Cold Start` · `5-Fold CV` · `Content-Based Filtering` · `Collaborative Filtering`
