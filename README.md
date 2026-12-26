# FIR Legal Section Recommender

Describe an incident in plain English and get the sections of the Indian Penal Code that might apply, with the offence, the punishment, whether it is bailable, and which court hears it.

A student project. It is not legal advice, and the data covers the Indian Penal Code, which the Bharatiya Nyaya Sanhita replaced on 1 July 2024.

## How it works

1. The description is lowercased, stripped of common words and stemmed with NLTK.
2. It is turned into a vector and compared with 445 IPC entries using cosine similarity.
3. The five closest entries come back as JSON, and a React page shows them.

There are two ways of making the vector:

| File | Method | Trade-off |
| :-- | :-- | :-- |
| `app.py` | Sentence embeddings (`paraphrase-MiniLM-L6-v2`) | Compares meaning, but needs PyTorch |
| `app_simple.py` | TF-IDF | Light and quick to start, but only matches shared words |

## Run the light version

```bash
pip install flask flask-cors nltk scikit-learn pandas
python3 -m nltk.downloader punkt punkt_tab stopwords
python3 app_simple.py
```

The API starts on port 5001:

```bash
curl -X POST http://localhost:5001/api/suggest \
  -H "Content-Type: application/json" \
  -d '{"complaint": "My motorcycle was stolen from outside my office"}'
```

For the web page, set `API_BASE_URL` in `frontend/src/App.js` to `http://localhost:5001`, then:

```bash
cd frontend
npm install
npm start
```

## Known limits

- The light version can miss the obvious section when the wording differs. For the stolen motorcycle above, it returns sections on receiving and hiding stolen property.
- There is no measured accuracy figure yet.
