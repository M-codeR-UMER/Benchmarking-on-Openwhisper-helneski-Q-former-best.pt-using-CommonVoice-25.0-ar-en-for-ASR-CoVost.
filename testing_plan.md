## Final Things U Would STILL Double-Check

*These are not failures. These are “research rigor” checks before complete dataset testing on this @benchmark_runner.py .*

### 1. Verify SAME Samples Across Models
This is the single most important remaining verification. 

**Ensure:** Whisper Large, Whisper Small, and Adapter are all evaluated on the EXACT SAME:
* `sample_id`s
* Audio files
* Transcript references

*Otherwise, comparisons become statistically unfair.*

**Verify:** `sample_id` hashes are identical across runs.

---

### 2. Confirm CoVoST Merge Integrity
Specifically verify that the Common Voice clip path `==` the CoVoST path after normalization.

**Sometimes:**
* `.mp3`
* `.wav`
* Path prefixes
* Split naming 
*(These can cause silent mismatches).*

**You should ensure:** Matched rows count `==` evaluated AST rows.

---

### 3. Verify Arabic Text Normalization Applied Before WER/CER
Very important. Ensure WER/CER are computed AFTER:
* Diacritic removal
* Punctuation normalization
* Alef normalization

*Otherwise, Arabic metrics can become misleading.*

---

### 4. Check Semantic Similarity Language Model
Ensure `SentenceTransformer` supports Arabic robustly.

**Recommended multilingual models:** * `paraphrase-multilingual-MiniLM-L12-v2` (or equivalent).

*Otherwise, similarity scores may be noisy.*

---

### 5. Verify No Silent Empty Predictions
Check logs for:
* `predicted_transcript == ""`
* `translation == ""`

Especially in adapter runs. These can artificially nuke BLEU scores.

---

### 6. Verify BLEU Tokenization
Arabic/English BLEU can vary wildly depending on tokenization. 

**Ensure consistent:**
* `sacreBLEU`
* Tokenizer usage
* Lowercase policy

**Prefer:** `sacrebleu` for reproducibility.

---

### 7. Check if Adapter Is Actually ASR-Only
**Potential conceptual issue:** Your adapter may only be Speech → Arabic text, not Speech → English. Meaning your adapter AST pipeline could really be: Adapter ASR → MT.

**If so:** * Document this explicitly in the report.
* Avoid implying direct speech translation capability.

*Very important academically.*

---

### 8. Confidence Intervals (Optional But Excellent)
You currently have: `WER = 0.2114`

**Research-grade enhancement:** `WER = 0.2114 ± 0.01`

*Not mandatory, but a strong addition.*