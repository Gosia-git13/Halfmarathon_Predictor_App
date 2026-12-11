# ⏱️ Half-marathon Time Predictor

A Streamlit app that estimates your half-marathon finish time from a short description of yourself.

**Live demo:** https://halfmarathonpredictortool.streamlit.app/

1. The user describes themselves in free text (in English or Polish).
2. An OpenAI model (`gpt-4o-mini`) extracts gender, age and 5 km time from the text.
3. The user can check and correct the extracted data, or try a different gender, age or 5 km time.
4. A machine learning model predicts the half-marathon finish time.

## Data and model

- Training data: about 18,000 results from the Wrocław Half Marathon (2023–2024).
- Features: gender, age and 5 km split time.
- Model: Huber Regressor, selected with PyCaret by the lowest MAE in 5-fold cross-validation.
- Test set result: MAE of about 5 minutes (296 s), R² = 0.88.

## LLM monitoring

Every extraction is logged in Langfuse with two quality scores:
- `extraction_complete`: whether all three fields were extracted,
- `data_completeness`: the share of fields extracted.

## Tech stack

- Python, pandas, PyCaret, scikit-learn, Streamlit, OpenAI API, Langfuse

## Getting started

Requires Python 3.11.

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file with your API keys:

   ```
   OPENAI_API_KEY=...
   LANGFUSE_PUBLIC_KEY=...
   LANGFUSE_SECRET_KEY=...
   LANGFUSE_BASE_URL=...
   ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

## Limitations

The model was trained on 5 km split times from the half marathon itself. A time from a separate 5 km race is usually faster, so the prediction may be too optimistic.

---

Built as part of the *Data Scientist with AI* course.