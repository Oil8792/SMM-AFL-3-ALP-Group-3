"""Streamlit demo: Yukkuri Chaban-geki trademark scandal, good-faith criticism vs bad-faith attacks."""
import os, re
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from predictor import Predictor
from scrubber import parse_comment, scrub

st.set_page_config(page_title="Yukkuri scandal comment classifier", layout="wide")
MAX_COMMENTS = 200
HERE = Path(__file__).parent

def setting(name, default=""):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)

@st.cache_resource(show_spinner="Loading the model (first visit only)...")
def load_model():
    repo_id = setting("HF_MODEL_ID")
    if repo_id:
        from huggingface_hub import snapshot_download
        return Predictor(snapshot_download(repo_id))
    return Predictor(HERE / "model")

def video_id_from(link):
    link = link.strip()
    if re.search(r"youtube\.com/(@|channel/|user/|c/)", link):
        raise ValueError("That is a link to a user or channel profile. This demo only analyses videos, not people.")
    m = re.match(r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|live/|embed/)|youtu\.be/)([\w-]{11})(?:[?&#/].*)?$", link)
    if not m:
        raise ValueError("That does not look like a YouTube video link. Example: https://www.youtube.com/watch?v=XXXXXXXXXXX")
    return m.group(1)

MESSAGES = {
    "quotaExceeded": "Today's YouTube API quota is used up. Please try again tomorrow.",
    "rateLimitExceeded": "Too many requests to YouTube right now. Wait a minute and try again.",
    "commentsDisabled": "Comments are turned off for this video.",
    "videoNotFound": "This video does not exist, was deleted or is private.",
    "forbidden": "This video's comments are not public.",
}

def youtube_get(resource, params):
    try:
        r = requests.get("https://www.googleapis.com/youtube/v3/" + resource, params=params, timeout=20)
    except requests.RequestException:
        raise ValueError("Could not reach YouTube. Check the connection and try again.")
    if r.status_code != 200:
        try:
            reason = r.json()["error"]["errors"][0]["reason"]
        except Exception:
            reason = str(r.status_code)
        raise ValueError(MESSAGES.get(reason, f"YouTube returned an error ({reason})."))
    return r.json()

def thread_comments(item, key, limit):
    """The top-level comment and up to about `limit` comments of its thread in total."""
    top = item["snippet"]["topLevelComment"]
    replies = item.get("replies", {}).get("comments", [])
    total = item["snippet"].get("totalReplyCount", 0)
    if total > len(replies) and limit > 1:               # commentThreads bundles only a few replies
        replies, token = [], None
        while len(replies) < limit - 1:
            params = {"part": "snippet", "parentId": top["id"], "maxResults": 100, "textFormat": "html", "key": key}
            if token:
                params["pageToken"] = token
            data = youtube_get("comments", params)
            replies += data.get("items", [])
            token = data.get("nextPageToken")
            if not token:
                break
    return [top] + sorted(replies, key=lambda c: c["snippet"]["publishedAt"])

@st.cache_data(ttl=900, show_spinner="Fetching public comments...")
def fetch_comments(video_id):
    key = setting("YOUTUBE_API_KEY")
    if not key:
        raise ValueError("The app has no YOUTUBE_API_KEY configured.")
    terms = [t.strip() for t in setting("REDACT_TERMS").split(",") if t.strip()]     # kept in Secrets, not in the repo
    rows, token = [], None
    while len(rows) < MAX_COMMENTS:
        params = {"part": "snippet,replies", "videoId": video_id, "maxResults": 100, "textFormat": "html", "key": key}
        if token:
            params["pageToken"] = token
        data = youtube_get("commentThreads", params)
        for item in data.get("items", []):
            comments = thread_comments(item, key, MAX_COMMENTS - len(rows))
            names = [c["snippet"].get("authorDisplayName", "").lstrip("@") for c in comments]
            for c in comments:
                s = c["snippet"]
                raw, _, _, label = parse_comment(s)
                rows.append({"time": s["publishedAt"], "text": scrub(raw, names + [label], terms)})
            if len(rows) >= MAX_COMMENTS:
                break
        token = data.get("nextPageToken")
        if not token:
            break
    return pd.DataFrame(rows[:MAX_COMMENTS], columns=["time", "text"])

def page_single():
    st.title("Classify one comment")
    st.caption("Good-faith criticism, bad-faith personal attack, or other. Japanese or English.")
    text = st.text_area("Paste a comment", height=120)
    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Please paste a comment first.")
            return
        model = load_model()
        p = model.predict_proba([text])[0]
        i = int(p.argmax())
        c1, c2 = st.columns(2)
        c1.metric("Predicted label", model.classes[i])
        c2.metric("Confidence", f"{p[i]:.1%}")
        st.bar_chart(pd.Series(p, index=model.classes, name="probability"), horizontal=True)
        st.info("This is model output and can be wrong, especially with sarcasm and slang.")

def page_link():
    st.title("Analyse the comments of a video")
    st.caption(f"Fetches up to {MAX_COMMENTS} public comments. Usernames are not shown or stored.")
    link = st.text_input("YouTube video link", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("Analyse", type="primary"):
        try:
            data = fetch_comments(video_id_from(link))
        except ValueError as e:
            st.error(str(e))
            return
        if data.empty:
            st.warning("This video has no public comments.")
            return
        model = load_model()
        p = model.predict_proba(data["text"].tolist())
        data["label"] = [model.classes[i] for i in p.argmax(1)]
        data["confidence"] = p.max(1).round(2)
        st.subheader(f"Label mix ({len(data)} comments)")
        st.bar_chart(data["label"].value_counts(), horizontal=True)
        st.subheader("Timeline")
        when = pd.to_datetime(data["time"], utc=True).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
        span = when.max() - when.min()
        freq = "h" if span < pd.Timedelta(days=3) else "D" if span < pd.Timedelta(days=180) else "MS"
        timeline = data.assign(t=when).set_index("t").groupby("label").resample(freq).size().unstack(0).fillna(0)
        st.bar_chart(timeline)
        st.subheader("Comments")
        st.dataframe(data[["time", "label", "confidence", "text"]], hide_index=True)

def page_results():
    st.title("Results from our dataset")
    st.caption("YouTube comments about the scandal, 15 May to 15 June 2022 (JST). Labels are model predictions.")
    d = HERE / "demo_data"
    daily = pd.read_csv(d / "daily_labels.csv", index_col=0, parse_dates=True)
    st.subheader("Comments per day by predicted label")
    st.bar_chart(daily)
    st.subheader("Model comparison on the test set")
    st.dataframe(pd.read_csv(d / "test_results.csv"), hide_index=True)
    for name, title in [("reply_network.png", "Reply network"),
                        ("integration_1_label_by_community.png", "Label mix by community"),
                        ("integration_2_bridges.png", "Bridge accounts vs other accounts")]:
        if (d / name).exists():
            st.subheader(title)
            st.image(str(d / name))

st.navigation([st.Page(page_single, title="Single comment", default=True),
               st.Page(page_link, title="Video link"),
               st.Page(page_results, title="Dataset results")]).run()
