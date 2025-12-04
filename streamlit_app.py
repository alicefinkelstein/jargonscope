# app.py
"""
JargonScope: Surprising Word Highlighter
Run:
    pip install streamlit transformers torch nltk scikit-learn requests matplotlib scipy
    streamlit run app.py
"""

import streamlit as st
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
import math
import requests
from html import escape
import nltk
from nltk.tokenize import sent_tokenize
from time import sleep
import collections
import numpy as np
import re
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


# Common English stopwords
STOPWORDS = set([
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "has", "he", "her", "here", "his", "how", "i", "if", "in", "is", "it", "its",
    "just", "me", "no", "not", "of", "on", "or", "out", "she", "so", "some", "than",
    "that", "the", "this", "to", "too", "was", "we", "what", "where", "which", "who",
    "why", "will", "with", "you", "your", "about", "above", "after", "again", "all",
    "am", "any", "because", "before", "both", "can", "could", "did", "do", "does",
    "down", "during", "each", "few", "had", "have", "having", "he", "him", "himself",
    "hers", "herself", "him", "himself", "more", "most", "my", "myself", "our", "ours",
    "ourselves", "over", "should", "such", "then", "there", "these", "they", "them",
    "theirs", "themselves", "these", "those", "under", "until", "up", "very", "we",
    "were", "while", "would", "yourself", "yourselves", "hours", "day", "days", "time",
    "has", "have", "do", "does", "also", "may", "might", "must", "shall"
])


# Page config & NLTK
st.set_page_config(page_title="JargonScope: Surprising Word Highlighter", layout="wide")
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
nltk.download('punkt', quiet=True)

# ---------------------------
# MODEL LOADING
@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer(model_name="distilroberta-base"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()
    return model, tokenizer

model_name = "distilroberta-base"
model, tokenizer = load_model_and_tokenizer(model_name)

# ---------------------------
# FIELD CORPORA (placeholders)
FIELD_CORPORA = {
    "Mathematics": (
        "theorem proof algebra topology manifold vector space eigenvalue integral "
        "conjecture lemma corollary homology manifold ring field group"
    ),
    "Biology": (
        "cell protein gene genome expression mutation organism phenotype sequencing "
        "transcription translation receptor ligand enzyme metabolism"
    ),
    "Computer Science": (
        "algorithm complexity neural network optimization computation recursion "
        "graph database compiler cryptography machine learning data structure"
    ),
}

# ---------------------------
# UTILS: distributions, entropy, KL
def build_word_distribution(text):
    words = [
        w.strip(".,()[];:\"'").lower()
        for w in re.findall(r"\b\w+\b", text)
        if any(c.isalpha() for c in w)
    ]
    counts = collections.Counter(words)
    total = sum(counts.values()) + 1e-12
    return {w: c / total for w, c in counts.items()}

def entropy(dist):
    return -sum(p * math.log2(p) for p in dist.values() if p > 0)

def kl_divergence(p, q):
    eps = 1e-12
    keys = set(p.keys()) | set(q.keys())
    return sum(p.get(k, eps) * math.log2((p.get(k, eps)) / (q.get(k, eps))) for k in keys)

# ---------------------------
# Definition API toggle & fetchers
st.sidebar.header("Definition Options")
definition_source = st.sidebar.radio("Definition source", ["General English", "Biology"])

# General dictionary
@st.cache_data(show_spinner=False)
def fetch_definitions_for_words_general(words):
    session = requests.Session()
    results = {}
    for w in words:
        key = w.strip(".,()[];:\"'").lower()
        if not key:
            results[w] = ["No definition found."]
            continue
        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{key}"
        defs = None
        for attempt in range(3):
            try:
                r = session.get(url, timeout=3.0)
                if r.status_code == 200:
                    data = r.json()
                    defs_list = []
                    # dictionaryapi.dev format
                    if isinstance(data, list) and len(data) > 0:
                        for meaning in data[0].get("meanings", []):
                            for d in meaning.get("definitions", []):
                                defs_list.append(d.get("definition", ""))
                    defs = defs_list if defs_list else ["No definition found."]
                    break
                elif r.status_code == 404:
                    defs = ["No definition found."]
                    break
                else:
                    sleep(0.2 * (attempt + 1))
            except Exception:
                sleep(0.2 * (attempt + 1))
        if defs is None:
            defs = ["No definition found."]
        results[w] = defs
    return results

# Biology: MeSH via NCBI E-utilities
def fetch_biology_definition_mesh(word):
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params_search = {"db": "mesh", "term": word, "retmode": "json", "retmax": 1}
    try:
        r = requests.get(base_url, params=params_search, timeout=5)
        r.raise_for_status()
        data = r.json()
        idlist = data.get("esearchresult", {}).get("idlist", [])
        if not idlist:
            return []
        mesh_id = idlist[0]
        summary_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        params_summary = {"db": "mesh", "id": mesh_id, "retmode": "json"}
        r2 = requests.get(summary_url, params=params_summary, timeout=5)
        r2.raise_for_status()
        summary_data = r2.json()
        docsum = summary_data.get("result", {}).get(mesh_id, {})
        # try description or scope
        definition = ""
        if isinstance(docsum, dict):
            # documentation format varies; attempt common keys
            definition = docsum.get("ds_mesh", {}).get("description", "") or docsum.get("scope", "") or ""
        if definition:
            return [definition]
        return []
    except Exception:
        return []

# Biology: NCIT via BioPortal (public search endpoint)
def fetch_biology_definition_ncit(word):
    url = "https://data.bioontology.org/search"
    params = {"q": word, "ontologies": "ncit", "require_exact_match": "true", "pagesize": 1}
    headers = {"Accept": "application/json"}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=5)
        r.raise_for_status()
        data = r.json()
        collection = data.get("collection", [])
        if not collection:
            return []
        concept = collection[0]
        defs = []
        # "definition" or "definitions" may be present
        if "definition" in concept:
            if isinstance(concept["definition"], list):
                for d in concept["definition"]:
                    if isinstance(d, dict):
                        v = d.get("value", "")
                        if v:
                            defs.append(v)
                    elif isinstance(d, str):
                        defs.append(d)
            elif isinstance(concept["definition"], str):
                defs.append(concept["definition"])
        elif "definitions" in concept:
            for d in concept["definitions"]:
                v = d.get("value", "")
                if v:
                    defs.append(v)
        return [d for d in defs if d]
    except Exception:
        return []

@st.cache_data(show_spinner=False)
def fetch_definitions_for_words_biology(words):
    results = {}
    for w in words:
        key = w.strip(".,()[];:\"'").lower()
        if not key:
            results[w] = ["No definition found."]
            continue
        defs = []
        defs = fetch_biology_definition_mesh(key)
        if not defs:
            defs = fetch_biology_definition_ncit(key)
        if not defs:
            # fallback to general
            fallback = fetch_definitions_for_words_general([key])
            defs = fallback.get(key, ["No definition found."])
        results[w] = defs if defs else ["No definition found."]
    return results

def fetch_definitions(words, use_bio=False):
    # wrapper to call appropriate cached function
    if use_bio:
        return fetch_definitions_for_words_biology(words)
    else:
        return fetch_definitions_for_words_general(words)

# ---------------------------
# CORE: compute surprisal for a word in context
def compute_surprisal_for_word(model, tokenizer, text, word_index):
    words = text.split()
    if word_index < 0 or word_index >= len(words):
        return 0.0
    # naive char-span mapping (heuristic)
    start_char = 0
    word_positions = []
    for w in words:
        word_positions.append((start_char, start_char + len(w)))
        start_char += len(w) + 1
    word_start, word_end = word_positions[word_index]
    encoding = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=512)
    input_ids = encoding["input_ids"].clone()
    attention_mask = encoding["attention_mask"]
    offsets = encoding["offset_mapping"][0].tolist()
    tokens_to_mask = []
    for token_idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end == 0 and tok_start == 0:
            continue
        if tok_start < word_end and tok_end > word_start:
            tokens_to_mask.append(token_idx)
    if not tokens_to_mask:
        return 0.0
    masked_input_ids = input_ids.clone()
    for t_idx in tokens_to_mask:
        masked_input_ids[0, t_idx] = tokenizer.mask_token_id
    with torch.no_grad():
        outputs = model(masked_input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
    surprisal_bits_total = 0.0
    for t_idx in tokens_to_mask:
        true_token_id = int(input_ids[0, t_idx])
        prob_true = float(probs[0, t_idx, true_token_id].item())
        prob_true = max(prob_true, 1e-12)
        surprisal_bits_total += -math.log2(prob_true)
    return float(surprisal_bits_total / len(tokens_to_mask))

def score_text_surprisal(model, tokenizer, text, min_word_length=3, max_words=None):
    words = text.split()
    N = len(words)
    scores = [0.0] * N
    limit = N if (max_words is None or max_words == 0) else min(N, max_words)
    sentences = sent_tokenize(text)
    word_to_sentence = {}
    word_idx = 0
    for sent in sentences:
        sent_words = sent.split()
        for _ in sent_words:
            if word_idx < N:
                word_to_sentence[word_idx] = sent
            word_idx += 1
    for i in range(limit):
        w = words[i].strip(".,()[];:\"'")
        if len(w) < min_word_length or not any(c.isalpha() for c in w):
            scores[i] = 0.0
            continue
        sent_context = word_to_sentence.get(i, text)
        try:
            word_pos = sent_context.split().index(words[i])
        except ValueError:
            word_pos = 0
        try:
            scores[i] = compute_surprisal_for_word(model, tokenizer, sent_context, word_pos)
        except Exception:
            scores[i] = 0.0
    return words, scores

def sentence_surprisal_list(model, tokenizer, sentences, max_sentences=None):
    max_n = len(sentences) if (max_sentences is None or max_sentences == 0) else min(len(sentences), max_sentences)
    sent_scores = []
    for i in range(max_n):
        sent = sentences[i]
        words, scores = score_text_surprisal(model, tokenizer, sent)
        avg_s = float(np.mean([s for s in scores if s > 0]) if any(s > 0 for s in scores) else 0.0)
        sent_scores.append(avg_s)
    return sent_scores

# ---------------------------
# READER SIMULATION module

# small domain vocab examples (expandable)
BIO_VOCAB = set("chromatin epitope oncogene kinase phosphorylation cytokine apoptosis ribosome polymerase transcription translation enhancer promoter exon intron methylation histone genome allele genotype phenotype mutation immune receptor ligand enzyme metabolism".split())
CS_VOCAB = set("algorithm recursion compiler cryptography optimization tensor neural network backpropagation gradient inference dataset model transformer attention embedding".split())
MATH_VOCAB = set("manifold eigenvalue covariant homology lemma theorem integral topology algebra ring group".split())

def simulate_reader_knowledge_list(unique_words, base_prob=0.4, domain_words=set(), domain_bonus=0.3):
    """
    Return dict mapping word->known (True/False), sampled for a simulated reader.
    Use domain_words set to increase probability of being known.
    NOTE: This is NOT cached so each call generates different randomness.
    """
    knowledge = {}
    for w in unique_words:
        wl = w.lower()
        p = base_prob
        if wl in domain_words:
            p = min(1.0, p + domain_bonus)
        known = (np.random.rand() < p)
        knowledge[wl] = bool(known)
    return knowledge

def compute_expected_comprehension(words, knowledge_map, definitions_map):
    """
    Compute comprehension score for a token list:
      known word -> +1
      unknown + has definition -> +0.7
      unknown + no definition -> +0.0
    returns normalized score in [0,1]
    """
    total = 0.0
    for w in words:
        key = w.lower()
        if knowledge_map.get(key, False):
            total += 1.0
        else:
            # if definition exists (non-empty)
            defs = definitions_map.get(key) if definitions_map else None
            if defs and any(d.strip() for d in defs):
                total += 0.7
            else:
                total += 0.0
    return total / max(1, len(words))

def run_reader_simulation(
    original_text,
    enhanced_text,
    baseline_summary,
    definitions_map,
    domain_words=set(),
    n_sim=300,
    base_prob=0.4,
    domain_bonus=0.3,
    filter_mode="none",
    jargon_words_set=None,
):
    """
    Run Monte Carlo simulation:
      returns a dict containing sample arrays, means/stds, and per-term expected penalty
      filter_mode: "none", "stopwords", or "jargon"
      jargon_words_set: set of jargon words (used if filter_mode="jargon")
    """
    orig_tokens = [w.lower() for w in re.findall(r"\b\w+\b", original_text)]
    enh_tokens = [w.lower() for w in re.findall(r"\b\w+\b", enhanced_text)]
    base_tokens = [w.lower() for w in re.findall(r"\b\w+\b", baseline_summary)]

    all_unique = sorted(set(orig_tokens + enh_tokens + base_tokens))
    
    # Apply filtering based on mode
    if filter_mode == "stopwords":
        all_unique = [w for w in all_unique if w not in STOPWORDS]
    elif filter_mode == "jargon" and jargon_words_set:
        all_unique = [w for w in all_unique if w in jargon_words_set]

    orig_samples = []
    enh_samples = []
    base_samples = []

    # term-level penalty aggregator:
    term_penalty_accum = {w: 0.0 for w in all_unique}
    
    # Force random seed to NOT be cached—regenerate knowledge each time
    np.random.seed(None)
    
    for sim in range(n_sim):
        # Regenerate reader knowledge for each simulation
        knowledge = simulate_reader_knowledge_list(all_unique, base_prob=base_prob, domain_words=domain_words, domain_bonus=domain_bonus)

        s_orig = compute_expected_comprehension(orig_tokens, knowledge, {})  # original has no inline definitions
        s_enh = compute_expected_comprehension(enh_tokens, knowledge, definitions_map)
        s_base = compute_expected_comprehension(base_tokens, knowledge, {})  # assume baseline summary has no inline definitions

        orig_samples.append(s_orig)
        enh_samples.append(s_enh)
        base_samples.append(s_base)

        # accumulate per-term penalty: if unknown and no definition present in enhanced, penalty increases
        for t in all_unique:
            known = knowledge.get(t, False)
            defs = definitions_map.get(t, []) if definitions_map else []
            # penalty = 1 if unknown and no def (i.e., reduces comprehension by 1), 0.3 if unknown but has def (since we assign 0.7 instead of 1)
            if not known:
                if defs and any(d.strip() for d in defs):
                    # penalty relative to full knowledge is 0.3 (1 - 0.7)
                    term_penalty_accum[t] += 0.3
                else:
                    term_penalty_accum[t] += 1.0
            else:
                term_penalty_accum[t] += 0.0

    # compute averages and stds
    orig_arr = np.array(orig_samples)
    enh_arr = np.array(enh_samples)
    base_arr = np.array(base_samples)

    term_scores = {t: term_penalty_accum[t] / n_sim for t in term_penalty_accum}
    
    # Also compute term scores for only the original article words
    orig_unique = set(orig_tokens)
    term_scores_original = {t: term_penalty_accum.get(t, 0.0) / n_sim for t in orig_unique}

    return {
        "original_samples": orig_arr,
        "enhanced_samples": enh_arr,
        "baseline_samples": base_arr,
        "original_mean": float(orig_arr.mean()),
        "original_std": float(orig_arr.std()),
        "enhanced_mean": float(enh_arr.mean()),
        "enhanced_std": float(enh_arr.std()),
        "baseline_mean": float(base_arr.mean()),
        "baseline_std": float(base_arr.std()),
        "term_scores": term_scores,
        "term_scores_original": term_scores_original,
    }

# ---------------------------
# STREAMLIT UI - Controls
st.title("JargonScope: Surprising Word Highlighter")
st.markdown("*Identify jargon, fetch definitions, analyze field terminology, and simulate reader comprehension.*")

st.sidebar.header("Controls")
jargon_thresh = st.sidebar.slider("Jargon threshold (surprisal bits)", 0.0, 20.0, 7.0, 0.1)
min_word_length = st.sidebar.slider("Min word length to consider", 3, 8, 3)
max_words_to_score = st.sidebar.number_input("Max words to score (0 = unlimited)", min_value=0, value=100, step=1)
max_sentences = st.sidebar.number_input("Max sentences to compute (0 = unlimited)", min_value=0, value=10, step=1)
quick_mode = st.sidebar.checkbox("Quick Mode (faster, less comprehensive)", value=False)



input_text = st.text_area("Paste your scientific text here:", height=300)

st.sidebar.header("Field corpora")
selected_fields = st.sidebar.multiselect("Fields to compare", list(FIELD_CORPORA.keys()), default=list(FIELD_CORPORA.keys()))

# ---------------------------
# MAIN PROCESSING
# ---------------------------
if input_text:
    with st.spinner("Computing surprisal and sentence scores (may take a while)..."):
        max_words_limit = None if max_words_to_score == 0 else max_words_to_score
        max_sents_limit = None if max_sentences == 0 else max_sentences

        words, surprisal_scores = score_text_surprisal(model, tokenizer, input_text, min_word_length=min_word_length, max_words=max_words_limit)
        max_score = max(surprisal_scores) if surprisal_scores else 1.0

        # jargon words by threshold
        jargon_keys = []
        for w, s in zip(words, surprisal_scores):
            key = w.strip(".,()[];:\"'").lower()
            if key and s > jargon_thresh:
                jargon_keys.append(key)
        unique_jargon_words = sorted(set(jargon_keys))

        # fetch definitions according to toggle
        use_bio = (definition_source == "Biology")
        definitions_map = {}
        if unique_jargon_words:
            definitions_map = fetch_definitions(unique_jargon_words, use_bio=use_bio)
        else:
            definitions_map = {}

        # produce highlighted HTML
        def word_html(word, score):
            intensity = score / max_score if max_score > 0 else 0
            r = int(255 * intensity)
            g = int(200 * (1 - intensity))
            style = f"background: rgba({r},{g},80,0.9); padding: 0 3px; border-radius: 4px; cursor:pointer;"
            border = "border: 2px solid red;" if score > jargon_thresh else ""
            key = word.strip(".,()[];:\"'").lower()
            tooltip = ""
            if key in definitions_map:
                tooltip = "<br>".join(definitions_map.get(key, ["No definition found."]))
            html = f'<span style="{style} {border}" title="{escape(tooltip)}">{escape(word)}</span>'
            return html

        html_parts = [word_html(w, s) for w, s in zip(words, surprisal_scores)]
        html_text = " ".join(html_parts)

        sentences = sent_tokenize(input_text)
        sent_scores = sentence_surprisal_list(model, tokenizer, sentences, max_sentences=max_sents_limit) if not quick_mode else []

        # store useful state
        st.session_state.original_text = input_text
        st.session_state.words = words
        st.session_state.surprisal_scores = surprisal_scores
        st.session_state.jargon_words = unique_jargon_words
        st.session_state.definitions_map = definitions_map

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("**Highlighted Text**", unsafe_allow_html=True)
        st.markdown("*Hover over words for definitions • Red border = jargon*", unsafe_allow_html=True)
        st.markdown(html_text, unsafe_allow_html=True)

        if unique_jargon_words:
            st.markdown("**Top Jargon Words**")
            top_list = sorted(
                [(w, sum(s for ww, s in zip(words, surprisal_scores) if ww.strip(".,()[];:\"'").lower() == w.lower())) for w in unique_jargon_words],
                key=lambda x: -x[1]
            )
            rows = [{"word": w, "total_surprisal": f"{sc:.2f}"} for w, sc in top_list]
            st.table(rows)
        else:
            st.info("No words passed the jargon threshold. Try lowering the threshold.")

    with col2:
        st.markdown("**Sentence-Level Surprisal**")
        st.markdown("*Average surprisal per sentence (in bits)*")
        if sent_scores:
            st.bar_chart(sent_scores)
            for s, sc in zip(sentences[:len(sent_scores)], sent_scores):
                st.markdown(f"**{sc:.2f} bits:** {s}")
        else:
            st.write("No sentence scores computed (increase max sentences or reduce limits).")

        st.divider()
        st.markdown("**Field-Level Vocabulary Analysis**")
        article_dist = build_word_distribution(input_text)
        article_ent = entropy(article_dist)
        rows = []
        for fld in selected_fields:
            fld_text = FIELD_CORPORA.get(fld, "")
            fld_dist = build_word_distribution(fld_text)
            fld_ent = entropy(fld_dist)
            kl = kl_divergence(article_dist, fld_dist)
            rows.append({"field": fld, "field_entropy": f"{fld_ent:.3f}", "kl_divergence": f"{kl:.3f}"})
        st.table(rows)
        st.markdown(f"**Article entropy:** {article_ent:.3f} bits")

    # ---------------------------
    # Expected Gain Analysis

    st.divider()
    st.header("Expected Comprehension Gain")

    st.markdown("Estimate how much your comprehension would improve if you learned the definitions of the identified jargon words, and compare to an LLM-generated summary.")
    
    baseline_summary = st.text_area("Paste an LLM summary here (to compare):", height=120)

    # Simulation controls
    st.subheader("Reader Simulation Settings")
    n_sim = st.number_input("Number of simulated readers:", min_value=50, max_value=2000, value=150)
    base_prob = st.slider("Baseline probability of knowing any word:", 0.0, 1.0, 0.25, 0.05)
    domain_bonus = st.slider("Domain knowledge bonus (if word in domain list):", 0.0, 1.0, 0.2, 0.05)
    domain_word_list_text = st.text_area("Comma-separated domain words (for domain bonus):", value="")
    domain_words = set([w.strip().lower() for w in domain_word_list_text.split(",") if w.strip()])
    
    # Filter mode for term analysis
    filter_mode = st.radio("Filter words in term analysis:", ["None (all words)", "Remove stopwords", "Only jargon words"], index=0)
    filter_map = {"None (all words)": "none", "Remove stopwords": "stopwords", "Only jargon words": "jargon"}
    selected_filter = filter_map[filter_mode]

    if st.button("Compute expected gain"):
        with st.spinner("Running analysis..."):
            defs_map = st.session_state.definitions_map if "definitions_map" in st.session_state else {}
            # For expected gain: assume user learns all identified jargon words
            enhanced_text = input_text  # Same text, but user now knows jargon words
            
            # Pass jargon words for filtering if needed
            jargon_words_set = set(st.session_state.jargon_words) if "jargon_words" in st.session_state else None
            results = run_reader_simulation(
                original_text=input_text,
                enhanced_text=enhanced_text,
                baseline_summary=baseline_summary if baseline_summary else "",
                definitions_map=defs_map,
                domain_words=domain_words,
                n_sim=int(n_sim),
                base_prob=float(base_prob),
                domain_bonus=float(domain_bonus),
                filter_mode=selected_filter,
                jargon_words_set=jargon_words_set
            )
            st.session_state.sim_results = results

            # display summary numbers
            st.subheader("Simulation results (summary)")
            st.write(f"**Current understanding** (without learning definitions): {results['original_mean']:.3f} ± {results['original_std']:.3f}")
            st.write(f"**Expected gain** (if you learn the jargon word definitions): {results['enhanced_mean']:.3f} ± {results['enhanced_std']:.3f}")
            st.write(f"**LLM summary comprehension**: {results['baseline_mean']:.3f} ± {results['baseline_std']:.3f}")

            # Advanced bar chart w/ % labels and CI shading (smaller size)
            st.subheader("Comprehension Comparison")
            labels = ["Current", "If You Learn Jargon", "LLM Summary"]
            means = [results["original_mean"], results["enhanced_mean"], results["baseline_mean"]]
            stds = [results["original_std"], results["enhanced_std"], results["baseline_std"]]
            improvement_gain = (results["enhanced_mean"] - results["original_mean"]) / (results["original_mean"] + 1e-12) * 100
            improvement_llm = (results["baseline_mean"] - results["original_mean"]) / (results["original_mean"] + 1e-12) * 100

            fig, ax = plt.subplots(figsize=(4, 2.5))  # smaller size
            x = np.arange(len(labels))
            width = 0.6
            colors = ["#6baed6", "#31a354", "#fd8d3c"]
            bars = ax.bar(x, means, width, yerr=stds, capsize=6, color=colors)
            for i, (m, sd) in enumerate(zip(means, stds)):
                ax.fill_between([i - width/2, i + width/2], [m - sd, m - sd], [m + sd, m + sd], color=colors[i], alpha=0.15)
            def label_bar(i, value, pct):
                ax.text(i, value + max(stds)*0.12, f"{value:.3f}\n({pct:+.1f}%)", ha='center', va='bottom', fontsize=8, fontweight='bold')
            label_bar(0, means[0], 0.0)
            label_bar(1, means[1], improvement_gain)
            label_bar(2, means[2], improvement_llm)
            ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Expected comprehension score")
            ax.set_title("Comprehension: Current vs After Learning Jargon vs LLM Summary", fontsize=10)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            ymax = max(means) + max(stds)*2 + 0.1
            ax.set_ylim(0, ymax)
            plt.tight_layout()
            st.pyplot(fig)

            # Bootstrap CI and plot all bootstrap means
            st.subheader("Bootstrap 95% Confidence Intervals & Distribution")
            from scipy.stats import norm
            def bootstrap_ci(samples, n_boot=2000, ci=95):
                boot_means = []
                for _ in range(n_boot):
                    s = np.random.choice(samples, size=len(samples), replace=True)
                    boot_means.append(s.mean())
                lower = np.percentile(boot_means, (100 - ci)/2)
                upper = np.percentile(boot_means, 100 - (100 - ci)/2)
                return lower, upper, np.array(boot_means)
            ci_o = bootstrap_ci(results["original_samples"])
            ci_e = bootstrap_ci(results["enhanced_samples"])
            ci_b = bootstrap_ci(results["baseline_samples"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Current 95% CI", f"{ci_o[0]:.3f}–{ci_o[1]:.3f}")
            col2.metric("After Learning 95% CI", f"{ci_e[0]:.3f}–{ci_e[1]:.3f}")
            col3.metric("LLM Summary 95% CI", f"{ci_b[0]:.3f}–{ci_b[1]:.3f}")

            # Plot raw bootstrap values (not just means) and bootstrap means distribution side by side
            st.markdown("**Bootstrap Results**")
            col_boot1, col_boot2 = st.columns(2)
            with col_boot1:
                st.markdown("Raw Bootstrap Values (All Resampled Comprehension Scores)")
                fig_raw, ax_raw = plt.subplots(figsize=(4, 2.5))
                for samples, label, color in zip([results["original_samples"], results["enhanced_samples"], results["baseline_samples"]], ["Current", "After Learning", "LLM Summary"], ["#6baed6", "#31a354", "#fd8d3c"]):
                    ax_raw.scatter(np.arange(len(samples)), samples, s=8, alpha=0.5, label=label, color=color)
                ax_raw.set_xlabel("Sample Index")
                ax_raw.set_ylabel("Comprehension Score")
                ax_raw.legend(fontsize=8)
                ax_raw.set_title("Raw Bootstrap Comprehension Scores", fontsize=10)
                plt.tight_layout()
                st.pyplot(fig_raw)
            with col_boot2:
                st.markdown("Bootstrap Means Distribution (with Normal Fit)")
                fig_boot, ax_boot = plt.subplots(figsize=(4, 2.5))
                for boot_means, label, color in zip([ci_o[2], ci_e[2], ci_b[2]], ["Current", "After Learning", "LLM Summary"], ["#6baed6", "#31a354", "#fd8d3c"]):
                    ax_boot.hist(boot_means, bins=30, alpha=0.4, label=label, color=color, density=True)
                    # Fit normal distribution
                    mu, std = norm.fit(boot_means)
                    xmin, xmax = ax_boot.get_xlim()
                    xs = np.linspace(xmin, xmax, 200)
                    p = norm.pdf(xs, mu, std)
                    ax_boot.plot(xs, p, color=color, linestyle='--', linewidth=1.5)
                ax_boot.set_xlabel("Bootstrap mean"); ax_boot.set_ylabel("Density"); ax_boot.legend(fontsize=8)
                ax_boot.set_title("Bootstrap Means & Normal Fit", fontsize=10)
                plt.tight_layout()
                st.pyplot(fig_boot)

            # KDE density plots (smaller size)
            st.subheader("Density of Simulated Comprehension Scores")
            fig2, ax2 = plt.subplots(figsize=(4, 2.5))
            samples_dict = {
                "Current": (results["original_samples"], "#6baed6"),
                "After Learning Jargon": (results["enhanced_samples"], "#31a354"),
                "LLM Summary": (results["baseline_samples"], "#fd8d3c")
            }
            for label, (samples, col) in samples_dict.items():
                # Only use KDE if we have variance; otherwise use histogram
                if len(samples) > 1 and np.std(samples) > 1e-6:
                    try:
                        kde = gaussian_kde(samples)
                        xs = np.linspace(min(samples)*0.95, max(samples)*1.05, 200)
                        ax2.plot(xs, kde(xs), label=label, linewidth=2, color=col)
                    except Exception:
                        # Fallback to histogram if KDE fails
                        ax2.hist(samples, bins=10, density=True, alpha=0.4, label=label, color=col)
                else:
                    ax2.hist(samples, bins=10, density=True, alpha=0.4, label=label, color=col)
            ax2.set_xlabel("Comprehension score"); ax2.set_ylabel("Density"); ax2.legend(fontsize=8)
            if max(results["original_std"], results["enhanced_std"], results["baseline_std"]) < 1e-6:
                st.warning("⚠️ No variance detected—try lowering baseline probability, using longer text, or removing domain words.")
            plt.tight_layout()
            st.pyplot(fig2)

            # Per-term contribution (smaller bar chart) - using only original article words
            st.subheader("Top Terms Contributing to Comprehension Difficulty (Original Article)")
            term_scores_original = results.get("term_scores_original", {})
            sorted_terms = sorted(term_scores_original.items(), key=lambda x: x[1], reverse=True)
            top_n = st.sidebar.slider("Top N terms to show", min_value=5, max_value=50, value=20)
            top_terms = sorted_terms[:top_n]
            if top_terms:
                terms = [t for t, _ in top_terms]
                penalties = [p for _, p in top_terms]
                fig3, ax3 = plt.subplots(figsize=(4, max(2, len(terms)*0.18)))
                y = np.arange(len(terms))
                ax3.barh(y, penalties, color="#fb6a4a")
                ax3.set_yticks(y); ax3.set_yticklabels(terms, fontsize=8); ax3.invert_yaxis()
                ax3.set_xlabel("Expected comprehension penalty (higher = worse)", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig3)
                st.markdown("**Full Term Contributions (Original Article Words)**")
                df_table = {"Term": [t for t, _ in sorted_terms], "Contribution": [f"{p:.3f}" for _, p in sorted_terms]}
                st.dataframe(df_table)
            else:
                st.info("No term-level data available.")

# Footer notes
    st.divider()
st.markdown("""
**Notes & Future Ideas**

- Masked LM surprisal scoring is computationally expensive (one forward pass per masked token). Use small limits for interactive demos.
- Use domain-specific models (SciBERT, BioBERT) for biology texts to get more accurate surprisal estimates.
- The simulation uses a simple probabilistic reader model; real user testing is recommended for stronger claims.
""")
