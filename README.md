# MedAgent: blockchain-governed agentic triage

A research prototype of this pipeline:

```
user prompt ──► Agent (GPT-4o or any OpenAI-compatible LLM, or none)
                  │
                  ├─(2) Governance layer (MultiChain)
                  │       symptoms ──► every DRAP-registered medicine for them
                  │       ──► published to stream `drap_lookups`
                  │
                  ├─(3) NLP layer
                  │       symptom normalisation (lay English / Roman Urdu / triage abbreviations)
                  │       ──► BioBERT (fine-tuned)  ┐
                  │       ──► multi-hot vector ──► RF + SVM + GB ensemble ┘──► ranked ICD codes
                  │
                  ├─(4) Medicine SVM: ICD code + symptoms ──► therapeutic groups ──► generics
                  │       compliance check against the DRAP registry
                  │       ──► published to stream `recommendations` (linked to the lookup tx)
                  │
                  └─(5) Agent reply to the user
```

> **Not medical advice.** This is a research prototype trained on ~220 emergency
> department visits. It must not be used to treat real patients.

---

## Run the complete app on Windows (one click)

1. Extract `medagent_project.zip`, for example to `C:\Projects\medagent_project`.
2. Open that folder and double-click **`START_MEDAGENT.bat`**.
3. On first run the window does the following:
   * finds Python 3.10+ (installs Python 3.12 with winget if it's missing);
   * creates `.venv` and installs the packages;
   * rebuilds the models only if your scikit-learn version differs from the one they were trained with (once, 10–25 min);
   * downloads **MultiChain** into `multichain\`, creates the chain **`medchain`** in `chaindata\`, and starts the node in a minimised window (allow it if Windows Firewall asks);
   * writes the RPC port and password into `.env`;
   * starts the web app and opens **http://localhost:8000**.
4. Later runs start in a few seconds. Close the window to stop the app. `STOP_MULTICHAIN.bat` stops the node.

The app has four tabs:

| Tab | What it shows |
|---|---|
| Patient triage | Your symptoms run through the DRAP lookup on chain, the NLP layer (ICD codes) and the medicine SVM, followed by the agent's reply |
| Referral governance | Triage → Specialist → Scheduling, with Request 1 and Request 2 and the hidden-data and impostor cases. It shows what was sent, what was received, and the audit record |
| Agents & policy | The registry and trust contracts. Revoke or reinstate agents here |
| Blockchain explorer | The `medchain` streams and their items |

The header pill says `chain multichain` when the node is connected. If the download fails, it falls back to `local-ledger` and tells you how to add MultiChain by hand.

For **free LLM replies**, put a Groq key in `.env` (see `.env.example`) and restart. Linux/macOS: `bash scripts/run_local.sh`. Screenshots are in `docs/`.

## 0. Google Colab (no installation)

1. Open colab.research.google.com → **File → Upload notebook** → choose `MedAgent_Colab.ipynb`.
2. Run the cells from top to bottom. The first cell asks you to upload `medagent_project.zip`.
3. The notebook covers everything else: training, chat, a MultiChain node, BioBERT on a T4 GPU, and saving to Google Drive.

## 1. Quick start on your own computer (CPU, no GPU needed)

```bash
pip install -r requirements.txt
cp .env.example .env                 # fill in MultiChain + OpenAI values (both optional)
bash scripts/run_pipeline.sh         # rebuilds data + models (~35 min on CPU), then runs a demo
python -m medagent "i feel pain in my head"
python -m medagent                   # interactive chat
python -m medagent --json "sar mein dard aur bukhar hai"   # full structured output
```

The trained classical models are already included in `models/`, along with the small processed files. You can run `python -m medagent ...` straight away. The two 400k synthetic files are not shipped because of their size; `python -m medagent.preprocess` rebuilds them in about 20 minutes.

Without MultiChain settings, the agent writes to a local SHA-256 hash-chained
ledger in `ledger/`. Without an OpenAI key, it replies with a fixed template.

---

## 2. Project layout

```
medagent/
  config.py            all settings (env vars / .env)
  lexicon.py           symptom normalisation tables (lay, Roman Urdu, abbreviations)
  features.py          text -> canonical symptoms -> multi-hot vector
  knowledge.py         ICD -> therapeutic groups + emergency rules; formulary / registry loaders
  preprocess.py        merge triage + diagnosis, vocab, labels, 400k synthetic rows
  models.py            RF/SVM/GB ensemble, TF-IDF text model, medicine SVM
  train.py             evaluate on held-out real stays, then train final models
  train_biobert.py     BioBERT fine-tuning (GPU)
  nlp_layer.py         inference: BioBERT (or stand-in) + ensemble
  blockchain_layer.py  MultiChain JSON-RPC client, local ledger fallback, DRAP lookup, compliance
  agent.py             orchestrator + LLM reply
MedAgent_Colab.ipynb   step-by-step Google Colab notebook
data/raw/              triage.csv, diagnosis.csv (MIMIC-IV-ED)
data/knowledge/        therapeutic_groups.json, drap_registry_SAMPLE.csv, icd_catalog.csv
data/processed/        generated datasets
models/                classical.joblib, metrics_*.json, biobert-icd/ (after GPU training)
scripts/               run_pipeline.sh, setup_multichain.sh, make_sample_registry.py
tests/                 MultiChain client (mock node) + ledger tamper test
```

---

## 3. Data pipeline (`python -m medagent.preprocess`)

1. **Merge.** `triage.csv` and `diagnosis.csv` are joined on `stay_id`, giving 221 stays. Vitals are cleaned: pain scores above 10 are set to missing, a DBP of 879 is dropped, and a temperature of 36.5 °C is converted to °F.
2. **Labels.** ICD-9 E/V and ICD-10 V–Z codes are external-cause or status codes (for example "long-term use of insulin"), so they are removed. That leaves **246 diagnostic ICD codes**. Set `EXCLUDE_EXTERNAL_CODES=0` to keep all 288.
3. **Features.** Chief complaints and vitals are normalised to canonical concepts. "SOB" becomes dyspnea; "n/v/d" becomes nausea, vomiting and diarrhea; HR > 100 becomes tachycardia. The vocabulary is built from these concepts plus the ICD title words and is capped at `N_FEATURES=517`. **Your data yields 438 distinct meaningful words**, so the vector is 438 wide. The cap only applies when there are more.
   * `stays_multihot.csv` holds the real stays as a 0/1 matrix (one column per feature) with their ICD codes.
4. **Split before augmentation.** 20% of real stays (44) are held out for testing. They never feed the synthetic generator used in the evaluation run.
5. **Synthetic data.** 400,000 rows are written to each of `synthetic_eval.csv` (train stays only) and `synthetic_full.csv` (all stays). There are two kinds of rows:
   * **70% stay rows.** These rewrite a real complaint as patient-style text in English or Roman Urdu, with symptom dropout, vital-sign mentions, typos and upper-case triage style. Each row's label is one of the stay's codes, weighted toward the primary diagnosis.
   * **30% knowledge rows.** These describe each ICD title in clinical and lay words, for example "pain in my head" → R51 Headache. This lets symptom-only prompts reach the plain symptom codes.

   The multi-hot columns are stored sparsely in `*_multihot.npz`.

## 4. Models

| Component | What it does | Where |
|---|---|---|
| BioBERT | `dmis-lab/biobert-base-cased-v1.2` fine-tuned: text → ICD (246 classes) | `train_biobert.py` (GPU) |
| TF-IDF stand-in | Same task, used automatically until the BioBERT model exists | `models.py` |
| RF + SVM + GB | Soft-voting ensemble on the multi-hot vector → ICD | `models.py` |
| Medicine SVM | One-vs-rest LinearSVC: [ICD one-hot + symptoms] → 38 therapeutic groups | `models.py` |

The final ICD ranking is `0.6 × text model + 0.4 × ensemble`. Change the split with `BIOBERT_WEIGHT`.

### Training BioBERT (Colab / GPU)

```bash
pip install -r requirements-gpu.txt
python -m medagent.preprocess                                  # if data/processed is empty
python -m medagent.train_biobert --data synthetic_eval --epochs 2   # honest score -> models/metrics_biobert.json
python -m medagent.train_biobert --data synthetic_full --epochs 2   # final model -> models/biobert-icd/
```

At max_len 64 and batch 64, one epoch over 400k rows takes about 1–1.5 h on a T4. Use `--max-rows 100000` for a quicker run. Once `models/biobert-icd/` exists, the agent switches to BioBERT by itself (the output shows `text_model: biobert`).

### Results on held-out REAL stays (CPU models)

`hit@k` is the share of the 44 held-out stays where any of the stay's true ICD codes appears in the model's top k.

| Model | hit@1 | hit@3 | hit@5 |
|---|---|---|---|
| TF-IDF text model (BioBERT stand-in) | 0.16 | 0.27 | 0.32 |
| RF + SVM + GB ensemble | 0.20 | 0.41 | 0.43 |
| **Combined (what the agent uses)** | **0.23** | **0.43** | **0.43** |

The numbers for each member model and for the medicine SVM are in `models/metrics_classical.json`. BioBERT writes its own scores to `models/metrics_biobert.json`.

**Read these numbers in context.** Only 30 of the 44 test stays share any diagnosis code with a training stay. The other 14 can only be reached through the ICD-title knowledge rows, so even a perfect model is capped at roughly 0.7. Accuracy measured on synthetic rows would be close to 100% and would mean nothing, because those rows are rewrites of the same ~175 visits. Report the held-out real-stay numbers. More real visits, for example the full MIMIC-IV-ED with ~425k stays, is what will move them.

## 5. MultiChain governance layer

```bash
bash scripts/setup_multichain.sh medchain    # needs MultiChain 2.x installed
# copy the printed MULTICHAIN_PORT / MULTICHAIN_RPC_PASSWORD into .env
```

On first run the agent creates and subscribes to two open streams:

* `drap_lookups`: key = SHA-256 of the prompt (raw prompts are never stored). Data = symptoms + matching DRAP medicines.
* `recommendations`: same key. Data = ICD predictions, approved/blocked medicines and the `drap_lookup_tx` link.

Inspect them with `multichain-cli medchain liststreamkeyitems recommendations <key>`.
If the node is unreachable, `CHAIN_FALLBACK=local` writes to `ledger/*.jsonl`, and you can verify that file with
`python -c "from medagent.blockchain_layer import LocalLedger; print(LocalLedger().verify('recommendations'))"`.

## 6. DRAP registry: replace the sample

`data/knowledge/drap_registry_SAMPLE.csv` is a **placeholder**, not the DRAP register. It holds 111 common generics, each marked `SAMPLE_UNVERIFIED`, with no registration numbers. Put a real export in its place with the same columns:

```
generic_name, drug_class, indications (';'-separated symptom words), setting (OTC/Rx/Hospital), registration_no, status
```

Then set `DRAP_REGISTRY_CSV=path/to/file.csv`. Formulary medicines that are missing from the registry are **blocked**, and the block is recorded on chain.

## 7. Clinical knowledge you should review

* `data/knowledge/icd_catalog.csv` maps every ICD code to its therapeutic groups and an emergency flag. It is generated by rules in `knowledge.py` and can be edited directly; delete it to regenerate.
* `data/knowledge/therapeutic_groups.json` maps each group to generic medicines with their setting.
* Red-flag symptoms (chest pain, suicidal thoughts, seizure, …) always produce an urgent-care message, whatever the model predicts. These live in `lexicon.RED_FLAG_CONCEPTS`.

The medicine SVM learns from these curated tables, because MIMIC-IV-ED `triage` and `diagnosis` contain no medication data. For data-driven medicine suggestions, add MIMIC-IV-ED `medrecon.csv` / `pyxis.csv` and train the SVM on real dispensing.

## 8. LLM backend ("model-agnostic")

The agent talks to any **OpenAI-compatible** chat API:

| Provider | settings |
|---|---|
| OpenAI GPT-4o | `OPENAI_API_KEY=sk-...`, `LLM_MODEL=gpt-4o` |
| Local Ollama | `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, `LLM_MODEL=llama3.1` |
| Groq / OpenRouter | their base URL + key + model name |
| none | `LLM_BACKEND=none`: deterministic template reply |

The LLM only rewords the structured result. It is told not to add diagnoses or medicines.

## 9. Known limitations

* 221 visits is very little data. Common complaints are each linked to only one or two real visits, and those visits' codes carry over. For example, the only real visit with "diarrhea, vomiting" was coded portal-vein thrombosis, so that code tops the list for diarrhoea. The knowledge rows put "Diarrhea, unspecified" second, but it can't overtake the visit code without more real data.
* The symptom lexicon is rule-based. BioBERT is used as a classifier, not as a token-level NER model.
* The sample DRAP list and the formulary are illustrative and have not been checked by a pharmacist.

## 10a. DRAP shortlist pipeline (whiteboard flow) — first tab of the web app

`python -m medagent.drap_shortlist "i feel pain in my head"` or the **DRAP shortlist** tab.

| # | Step | Where |
|---|------|-------|
| 1 | Patient gives symptoms | prompt |
| 2 | Extract the symptoms | `SymptomExtractor` |
| 3 | Forward the request to DRAP | agent-signed request → stream `drap_requests` (prompt only as SHA-256) |
| 4 | DRAP reduces the search space | registry (111) → medicines whose indications or drug class match the symptoms |
| 5 | Make the smart contract | DRAP signs (Ed25519) contract `DRC-…`: candidates + hash, terms (shortlist ⊆ candidates, max 6, Rx needs a doctor, valid 10 min), SHA-256 of the contract code |
| 6 | Store in the repo | contract → stream `drap_contracts` |
| 7 | Forward the symptoms to the model | BioBERT/TF-IDF + RF/SVM/GB → top-3 ICD → medicine SVM groups (probability-weighted) |
| 8 | Shortlisted medicines | `execute_contract` reads the contract back from the repo, checks signature + code hash + expiry, ranks only DRAP candidates by model score; settlement → stream `drap_shortlists` |

The model's suggestions outside DRAP's search space are listed as *rejected*. On a real
MultiChain node the Smart Filter `medagent/streamfilter_shortlist.js` (installed
automatically as `shortlistfilter`) makes the chain itself refuse any settlement whose
shortlist contains a medicine that is not a candidate. Check on the node:

```
multichain-cli medchain liststreamkeyitems drap_contracts DRC-XXXXXXXX
multichain-cli medchain liststreamkeyitems drap_shortlists DRC-XXXXXXXX
multichain-cli medchain publish drap_shortlists DRC-0A1B2C3D "{\"json\":{\"contract_id\":\"DRC-0A1B2C3D\",\"status\":\"SETTLED\",\"candidates\":[\"Paracetamol\"],\"shortlist\":[\"Morphine\"],\"max_items\":6}}"
   -> rejected: "medicine outside the DRAP search space: Morphine"
```

## 10. Smart-city referral use case (three agents + blockchain governance)

`medagent/referral/` implements the referral use case. A Triage Agent (which uses the NLP layer above), a Specialist Agent and a Scheduling Agent come from different providers. They exchange signed, encrypted envelopes only through a governance gateway, which checks MultiChain smart contracts before delivering anything:

* **Registry contract** (`agent_registry`): agent DIDs, keys, role, provider and status. Records are signed by the Municipal Health Authority, and revocation takes effect on the next message.
* **Policy contract** (`access_policies`): the fields each recipient may receive per task, from `data/knowledge/referral_policy.json`. Anything not listed is denied by default.
* **Trust contract** (`trust_scores`): each violation costs 0.2 trust, and the agent is suspended below 0.5.
* **Audit contract** (`referral_audit`): metadata only. It is enforced by a whitelist and by the MultiChain Smart Filter `streamfilter_audit.js`.
* **Clinical Vault**: off-chain, AES-256-GCM, with a key sealed per authorised reader. Withheld values are quarantined there for the Privacy Officer.

```bash
python -m medagent.web.server        # browser app on http://localhost:8000
python -m medagent.referral.demo     # request 1 (booking only), request 2 (+ diagnosis & medications), extras
```
The trace is written to `ledger/referral_trace.json`. The design diagrams are in `docs/` (`architecture.png`, `sequence.png`).

## 11. Tests

```bash
python -m pytest -q tests
```
