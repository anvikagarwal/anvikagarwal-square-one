# IITG.ai Square One — Submission

- Name: Anvik Agarwal
- Roll Number: 260101016

## Overview (Task 1: Chess Player Elo Prediction)
Built an end-to-end tabular ML pipeline in `task1/solution.ipynb` to predict White and Black Elo ratings, evaluated on MAE:
1. **Audit & Cleaning:** Cleaned disguised nulls, duplicate `game_id` rows, mixed `result` formats, and invalid training ratings; removed training games with a missing rating or a rating gap above 200; recalculated `num_moves` from `moves_uci` and filled missing `result` values from final checkmates (`#`).
2. **EDA:** Analyzed rating distributions, time control, game length, and rating gap by result.
3. **Feature Engineering:** Extracted time-control features, per-side features from the moves (castling, early Queen moves, captures, checks, promotions, disambiguated moves, piece-type ratios, center-square moves), White-minus-Black differences, result, game length, and opening moves.
4. **Modeling:** 5-fold CV with LightGBM (MAE objective, early stopping), predicting `mean_elo` and `diff_elo`.
   - **5-Fold CV MAE:** 184.8126
   - Measured on the cleaned training data. Each validation fold was also used for early stopping, so the score may be slightly optimistic.

## Repository Structure
- `task1/solution.ipynb` — Full notebook (audit, cleaning, EDA, features, training, submission)
- `task1/submission.csv` — Final predictions (14,732 rows)
- `task1/requirements.txt` — Package versions from the Kaggle environment
