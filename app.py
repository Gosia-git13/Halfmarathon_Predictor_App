"""Half-marathon Time Predictor.

1. The user describes themselves in a text box.
2. An LLM (OpenAI) extracts gender, age and 5 km time from the description into a dictionary (JSON).
3. Langfuse logs every LLM call and the extraction quality metrics.
4. The user can check and correct the extracted data, or try a different 5 km time.
5. A PyCaret model, loaded from the model/ folder in the repository, predicts the half marathon finish time.
"""
import json
import os
from pathlib import Path
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import langfuse.openai  # noqa: F401 - importing it hooks OpenAI into Langfuse: every call is sent to Langfuse
from langfuse import get_client, observe
from openai import OpenAI
from pycaret.regression import load_model, predict_model

st.set_page_config(
    page_icon=":runner:",
    page_title="Half-marathon Time Predictor",
)

load_dotenv()   # loads the keys from the .env file

# --- Settings ----------------------------------------------------------------
LOCAL_MODEL_NAME = "halfmarathon_model"  # PyCaret adds the .pkl extension itself
LLM_MODEL = "gpt-4o-mini"                # OpenAI model that extracts the data from the text

FIELDS = {"gender": "gender", "age": "age", "time_5km_seconds": "5 km time"}

# The LLM returns "M"/"F"; the model was trained on Polish labels "M"/"K" (K = kobieta = woman)
GENDER_TO_MODEL = {"M": "M", "F": "K"}

SYSTEM_PROMPT = f"""Extract the runner's data from the text and return it as JSON.
The text may be in English or Polish.
If a piece of information is not in the text, return null - do not guess.
- gender: "M" (male) or "F" (female). Check these clues in order and use the first one that applies:
  1. A direct statement, in any language (e.g. "man", "woman", "male", "female",
     "mężczyzna", "kobieta", "facet") - this always wins over the name.
  2. Grammatical forms in Polish (e.g. "przebiegłam" -> "F", "przebiegłem" -> "M").
  3. The first name (e.g. "Anna" -> "F", "Tom" -> "M").
  Return null only if none of these clues is present, or the only clue is a name
  that can belong to both a woman and a man (e.g. "Alex", "Sasha", "Nikola").
- age: age in years.
  If the age is stated directly (e.g. "I'm 50", "50 years old", "mam 34 lata"), copy that number unchanged - do not calculate anything.
  Only if a 4-digit year of birth is given (e.g. "born in 1985", "rocznik 1985"),
  calculate: {date.today().year} - year of birth.
- time_5km_seconds: 5 km time in seconds, e.g. "25 minutes" -> 1500, "24:30" -> 1470.
  If a pace per km is given (e.g. "5:00 min/km"), multiply it by 5.

Examples:
"Mark, 41 years old, 5 km in 24 minutes" -> {{"gender": "M", "age": 41, "time_5km_seconds": 1440}}
"Ewa, rocznik 1985, 5 km biegam w 28:30" -> {{"gender": "F", "age": {date.today().year - 1985}, "time_5km_seconds": 1710}}
"I'm 60 and I run 5 km in half an hour" -> {{"gender": null, "age": 60, "time_5km_seconds": 1800}}
"Alex, 30, 5 km in 26 min" -> {{"gender": null, "age": 30, "time_5km_seconds": 1560}}
"Alex, kobieta, 30 lat, 5 km w 26 min" -> {{"gender": "F", "age": 30, "time_5km_seconds": 1560}}"""

# Structured output: the LLM must return exactly these fields (null = information missing)
# Any = "any type" - the openai library expects its own, very detailed type here
RESPONSE_FORMAT: Any = {
    "type": "json_schema",
    "json_schema": {
        "name": "runner_data",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "gender": {"type": ["string", "null"], "enum": ["M", "F", None]},
                "age": {"type": ["integer", "null"]},
                "time_5km_seconds": {"type": ["integer", "null"]},
            },
            "required": ["gender", "age", "time_5km_seconds"],
            "additionalProperties": False,
        },
    },
}

openai_client = OpenAI()   # takes the key from OPENAI_API_KEY in .env
langfuse_client = get_client()   # takes the keys and URL from LANGFUSE_* in .env


# --- Model from the repository -----------------------------------------------
MODEL_DIR = Path(__file__).parent / "model"   # model/ folder next to app.py, regardless of where the app is started from
@st.cache_resource   # loads the model once; new version = new commit, and an app restart clears the cache
def get_model():
    # 1. latest.json says which model version is in the repo
    latest = json.loads((MODEL_DIR / "latest.json").read_text())
    version = latest["version"]

    # 2. load the model from file (PyCaret adds .pkl itself)
    model: Any = load_model(str(MODEL_DIR / LOCAL_MODEL_NAME))   # Any: the editor doesn't know the exact type of the PyCaret pipeline

    # 3. model name = last step of the PyCaret pipeline (e.g. HuberRegressor)
    model_info = {"model_name": type(model.steps[-1][1]).__name__, "model_version": version}
    return model, model_info


# --- LLM + Langfuse ----------------------------------------------------------
@observe(name="extract-runner-data")   # the whole function = one trace in Langfuse
def extract_data(text, model_info):
    # Model name and version saved with the trace - Langfuse shows which model handled the request
    langfuse_client.update_current_span(
        metadata={**model_info, "host": os.getenv("APP_HOST", "local")})

    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format=RESPONSE_FORMAT,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    content = response.choices[0].message.content or "{}"   # empty response = all data missing
    data = json.loads(content)
    missing = [label for key, label in FIELDS.items() if data.get(key) is None]

    # LLM quality metrics, shown in Langfuse with this trace
    found = [key for key in FIELDS if data.get(key) is not None]   # fields the LLM extracted
    langfuse_client.score_current_trace(name="extraction_complete", value=0 if missing else 1)
    langfuse_client.score_current_trace(
        name="data_completeness",
        value=len(found) / len(FIELDS),
        comment=f"Fields found: {found}",
    )

    return data, missing


def format_time(seconds):
    """1500 -> '25:00', 6553 -> '1:49:13'"""
    h, rest = divmod(int(round(seconds)), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_time(text):
    """'27:30' -> 1650, '27' -> 1620 (minutes only), '1:02:30' -> 3750; invalid -> None"""
    try:
        parts = [int(part) for part in text.strip().split(":")]
    except ValueError:   # empty text or letters
        return None
    if len(parts) == 1:   # only minutes, e.g. "27"
        parts.append(0)
    seconds = 0
    for part in parts:   # each step: previous unit x 60 + next unit
        seconds = seconds * 60 + part
    return seconds


def predict_finish_time(model, gender, age, time_5km_seconds):
    # Column names and values must match those used when training the model
    runner = pd.DataFrame([{
        "gender": GENDER_TO_MODEL[gender],
        "age": age,
        "5km_time": time_5km_seconds,
    }])
    return predict_model(model, data=runner, verbose=False)["prediction_label"].iloc[0]


# --- User interface ----------------------------------------------------------
MIN_5KM, MAX_5KM = 10 * 60, 60 * 60   # accepted 5 km time range: 10-60 minutes
MIN_AGE, MAX_AGE = 10, 100            # accepted age range

st.title("🏃 Half-marathon Time Predictor")
st.markdown(":violet-background[:violet[✨ **AI-powered tool**]]")   # colored badge with an icon

# Section 1: introduction and description (border=True draws a frame around the section)
with st.container(border=True):
    st.subheader("🤔 Want to know how long it will take you to run a half marathon?")
    st.markdown("""
1. Introduce yourself and tell us your **gender**, **age** and **5 km time**.
2. Click **"Estimate my time"**.
3. The AI model will read the data from your description and estimate your finish time.
4. Check the data below and correct it if needed, or try a different 5 km time.
""")
    st.caption("The estimate is based on about 18,000 results from the Wrocław Half Marathon (2023–2024). "
               "The typical difference between the estimate and the actual result is about 5 minutes.")

    text = st.text_area("Tell us about yourself",
                        placeholder="E.g. Hi, I'm Anna, I'm 34 and I ran 5 km in 27 minutes.")

    if st.button("Estimate my time", type="primary", icon=":material/auto_awesome:"):
        if not text.strip():
            st.warning("Please tell us about yourself first.")
        else:
            with st.spinner("AI is analyzing your description..."):
                model, model_info = get_model()
                data, missing = extract_data(text, model_info)
                langfuse_client.flush()   # sends the data to Langfuse right away

            # Streamlit re-runs the whole script after every click or change.
            # session_state keeps values between re-runs; the widget keys below read them as starting values.
            age = data.get("age")
            time_5km = data.get("time_5km_seconds")
            st.session_state["gender"] = data.get("gender")
            st.session_state["age"] = age if age is not None and MIN_AGE <= age <= MAX_AGE else None
            st.session_state["time_5km"] = format_time(time_5km) if time_5km else ""
            st.session_state["extracted"] = True

# Sections 2 and 3: shown after the first estimate and kept when the user changes a field
if st.session_state.get("extracted"):
    with st.container(border=True):
        st.subheader("👤 Your data")
        st.caption("This is what the AI read from your description. Correct it if needed, "
                   "or try a different 5 km time - the estimate updates right away.")

        col_gender, col_age, col_time = st.columns(3)
        gender = col_gender.selectbox("Gender", options=["M", "F"], key="gender",
                                      format_func=lambda g: {"M": "male", "F": "female"}[g],
                                      placeholder="Select...")
        age = col_age.number_input("Age", min_value=MIN_AGE, max_value=MAX_AGE, step=1, key="age",
                                   placeholder="e.g. 34")
        time_text = col_time.text_input("5 km time (mm:ss)", key="time_5km", placeholder="e.g. 27:30")
        time_5km = parse_time(time_text)

        missing = [label for label, value in [("gender", gender), ("age", age), ("5 km time", time_text.strip())]
                   if not value]

        ready = False
        if missing:
            st.warning(f"Please fill in: **{', '.join(missing)}**.")
        elif time_5km is None:
            st.error("Please enter the 5 km time as minutes and seconds, e.g. 27:30.")
        elif not MIN_5KM <= time_5km <= MAX_5KM:
            st.error("Please enter a 5 km time between 10:00 and 60:00.")
        else:
            ready = True

    if ready:
        model, model_info = get_model()   # cached: loaded only once
        prediction = predict_finish_time(model, gender, age, time_5km)

        with st.container(border=True):
            st.subheader("🏁 Predicted finish time")
            st.metric("Predicted finish time", format_time(prediction), label_visibility="collapsed")
            st.caption("ℹ️ The model was trained on 5 km split times from the half marathon itself. If you entered "
                       "a time from a separate 5 km race, your actual result may be slower.")
            st.caption(f"LLM: {LLM_MODEL} · prediction model: {model_info['model_name']} "
                       f"(version {model_info['model_version']})")
