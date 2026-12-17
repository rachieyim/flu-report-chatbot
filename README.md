# Flu Report Chatbot (RAG)

A small retrieval-augmented generation (RAG) chatbot that answers questions about our DATA 275P final report, *Mapping Influenza Vulnerability: A Probabilistic Modeling Approach Across the Contiguous United States*.

- Team project repo: https://github.com/hahmed2k/influenza-outbreak
- Final report: https://github.com/hahmed2k/influenza-outbreak/tree/main/report

I built this chatbot separately, after the course, on top of the team's final report.

## How it works

1. **Load:** reads the report PDF page by page with `pypdf`.
2. **Chunk:** splits the text into chunks of about 150 words, with 30 words of overlap so ideas aren't cut in half (the 11-page report becomes 35 chunks).
3. **Embed and store:** stores the chunks in a [Chroma](https://www.trychroma.com/) vector database, which turns each chunk into an embedding using its built-in `all-MiniLM-L6-v2` model, running locally.
4. **Retrieve:** for each question, finds the 4 most similar chunks.
5. **Generate:** sends only those chunks and the question to Google's Gemini (`gemini-3.5-flash-lite`), with instructions to answer from the excerpts alone, say "I don't know" if the answer isn't there, and list the chunks it used.

## Example

```
You: What was the overall Moran's I?
(Retrieved: chunk-10 p.4, chunk-9 p.4, chunk-26 p.8, chunk-27 p.8)
Bot: Using each state's mean vulnerability across all weeks, the overall Moran's I was 0.422 (p = 0.001).
Chunks used: chunk-26

You: What was the error of the first Bayesian regression?
Bot: I don't know. The provided report excerpts describe the setup and priors for the baseline
Bayesian Logistic Regression model ... but they do not contain any error metrics or results.
Chunks used: None
```

The second answer is correct: the report gives no error metric for the first model, and the chatbot declined to make one up.

## Setup

```
pip install -r requirements.txt
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey), then set it (PowerShell):

```
$env:GEMINI_API_KEY="your-key-here"
```

Download the final report as a PDF and run:

```
python flu_report_chatbot.py report.pdf
```

## Issues I ran into

- **Library version conflict:** building the embeddings crashed with `'tokenizers.Tokenizer' object has no attribute 'enable_truncation'`. The installed `tokenizers` was version 1.0.0, which Chroma's embedding code doesn't support. Pinning `tokenizers<1.0` fixed it.
- **Retired model:** the first model I called, `gemini-2.5-flash`, returned a 404 because Google no longer offers it to new users. I switched to `gemini-3.5-flash-lite`, which the error message recommended.

## Limitations

- Math formulas in the PDF don't extract cleanly as text, so questions about equations may get messy answers.
- The chatbot is only as accurate as the report. If the report contains a mistake, the chatbot will repeat it.
- The database is rebuilt in memory each time the script starts.
