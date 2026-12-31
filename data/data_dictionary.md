# Data dictionary

`dataset_anonymised.csv`: 2,600 hand-labelled YouTube comments, one row per comment. Window: 15 May to 15 June 2022, JST.

| Column | Meaning |
|---|---|
| post_id | YouTube comment ID |
| author_id | HMAC-SHA256 of the author's channel ID with a private salt, first 16 hex characters |
| timestamp | Time of posting, ISO 8601, Asia/Tokyo (UTC+09:00) |
| text | Original comment text; @mentions, e-mails, phone numbers and profile links replaced by placeholders (not in the public file) |
| parent_id | ID of the comment this one replies to; empty for top-level comments |
| reply_to_author | Hashed author this comment replies to; empty for top-level comments |
| thread_id | ID of the top-level comment of the thread |
| source_url | Video the comment was posted under |
| label | Gold label: good_faith_criticism, bad_faith_attack, other |
| label_annotator_A, label_annotator_B | Independent labels, filled only for the 300 double-labelled comments |
| split | train / validation / test |
| language | ja / en/latin / other, detected from the script |
| reply_method | How the reply target was found: `link` (the @mention carries the account's link), `handle` or `mention` (the @name matched an earlier author in the thread), or `top_level` (fallback: assumed to be addressed to the author of the top-level comment); empty for top-level comments |

`all_posts_anonymised.csv` (submission ZIP only): 32,063 comments, every collected comment in the window, used for the network and integration analysis. Columns shared with the table above mean the same; `text` is anonymised in the same way. Additional columns:

| Column | Meaning |
|---|---|
| like_count | Likes on the comment when it was collected |
| predicted_label | Label predicted by the best model (not hand-labelled) |
| confidence | Model probability of the predicted label |
