# Good-faith criticism or bad-faith attack? YouTube comments on the Yukkuri Chaban-geki trademark scandal

## Problem
During the May 2022 *ゆっくり茶番劇* trademark scandal, fan communities produced both legitimate criticism and personal harassment. We classify YouTube comments (99.3% Japanese) into `good_faith_criticism`, `bad_faith_attack`, `other` and combine the predictions with the reply network, to help community-management teams decide where to respond and where to moderate.

## Data
- 32,063 public comments from 28 videos, 15 May to 15 June 2022 (JST), collected with YouTube Data API v3
- 30,883 after cleaning and de-duplication; 2,600 labelled by hand; 300 double-labelled (Cohen's kappa 0.710)
- The public files contain IDs, hashed author IDs, reply links and labels only (no comment text)

## Main results (test set)
| model | macro-F1 | accuracy |
|---|---|---|
| Japanese BERT | 0.593 | 0.762 |
| TF-IDF + LR | 0.572 | 0.792 |
| XLM-RoBERTa | 0.496 | 0.628 |
| RNN (LSTM/GRU) | 0.523 | 0.703 |

## Links
- Demo: TODO
- Model: TODO

## How to reproduce
1. Open the notebook in Google Colab with a T4 GPU.
2. Add the Colab secrets `YOUTUBE_API_KEY` and `HASH_SALT`.
3. Run all. The notebook pauses for video review and for the manual labelling steps and explains each one.
4. Results are written to `results/` and `figures/`. Seeds: 42 and 7; the split is stored in the `split` column.

## Run the demo locally
```
pip install -r requirements.txt
export HF_MODEL_ID=<our model on the Hugging Face Hub>
export YOUTUBE_API_KEY=<your key>
streamlit run app.py
```
On Streamlit Community Cloud, put `HF_MODEL_ID` and `YOUTUBE_API_KEY` in the app's Secrets.
