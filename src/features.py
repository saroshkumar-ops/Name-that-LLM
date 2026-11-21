import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', "now"
}

CONJUNCTIONS = {"and", "but", "so", "yet", "or", "nor", "however", "therefore", "moreover", "furthermore", "nevertheless"}

def extract_dense_stylometry_features(df):
    """
    Extracts rich, non-topical stylometric signatures:
    1. Punctuation densities (colons, semicolons, em-dashes, commas, parentheses)
    2. Syntactic cadence (sentence lengths, clause complexity)
    3. Lexical diversity (Type-Token Ratio, word length, stopword ratio)
    4. Morphological signatures (adverb density, conjunction openings, contractions)
    """
    feats = pd.DataFrame(index=df.index)
    texts = df["text"].astype(str)

    # 1. Length & Basic Counts
    char_lens = texts.str.len()
    words_list = texts.apply(lambda t: re.findall(r"\b[a-zA-Z0-9'-]+\b", t))
    word_counts = words_list.apply(lambda ws: len(ws)).clip(lower=1)
    
    feats["char_length"] = char_lens
    feats["word_count"] = word_counts
    
    # Average word length
    feats["avg_word_length"] = texts.apply(
        lambda t: np.mean([len(w) for w in re.findall(r"\b[a-zA-Z0-9'-]+\b", t)]) if len(re.findall(r"\b[a-zA-Z0-9'-]+\b", t)) > 0 else 0
    )

    # 2. Lexical Diversity & Vocabulary Profiling
    feats["type_token_ratio"] = words_list.apply(lambda ws: len(set(w.lower() for w in ws)) / (len(ws) + 1e-5))
    feats["stopword_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if w.lower() in STOPWORDS) / (len(ws) + 1e-5))
    feats["adverb_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if w.lower().endswith("ly")) / (len(ws) + 1e-5))

    # 3. Sentence Structure & Cadence
    raw_sentences = texts.apply(lambda t: [s.strip() for s in re.split(r"[.!?]+", t) if len(s.strip()) > 0])
    sent_counts = raw_sentences.apply(lambda ss: len(ss)).clip(lower=1)
    
    feats["sentence_count"] = sent_counts
    feats["avg_sentence_words"] = word_counts / sent_counts
    feats["avg_sentence_chars"] = char_lens / sent_counts

    # Sentence opening styles
    def get_conj_openings(sentences):
        count = 0
        for s in sentences:
            first_word = s.split()[0].lower().strip(" \t\n\r\"'([{") if len(s.split()) > 0 else ""
            if first_word in CONJUNCTIONS:
                count += 1
        return count / (len(sentences) + 1e-5)

    feats["conjunction_opening_ratio"] = raw_sentences.apply(get_conj_openings)

    # 4. Punctuation Densities (per 1,000 characters)
    scale = 1000.0 / (char_lens + 1e-5)
    feats["colon_density"] = texts.apply(lambda t: t.count(":")) * scale
    feats["semicolon_density"] = texts.apply(lambda t: t.count(";")) * scale
    feats["comma_density"] = texts.apply(lambda t: t.count(",")) * scale
    feats["question_density"] = texts.apply(lambda t: t.count("?")) * scale
    feats["exclamation_density"] = texts.apply(lambda t: t.count("!")) * scale
    feats["parentheses_density"] = texts.apply(lambda t: t.count("(") + t.count(")")) * scale
    feats["quote_density"] = texts.apply(lambda t: t.count('"') + t.count("'")) * scale
    feats["emdash_density"] = texts.apply(lambda t: t.count("—") + t.count("--")) * scale
    feats["hyphen_density"] = texts.apply(lambda t: t.count("-")) * scale
    feats["ellipsis_density"] = texts.apply(lambda t: t.count("...") + t.count("…")) * scale

    # Total Clause Delimiters (structural complexity)
    feats["clause_delimiter_density"] = feats["comma_density"] + feats["semicolon_density"] + feats["colon_density"] + feats["emdash_density"]

    # 5. Casing & Morphological Signatures
    feats["upper_char_ratio"] = texts.apply(lambda t: sum(1 for c in t if c.isupper()) / (len(t) + 1e-5))
    feats["digit_ratio"] = texts.apply(lambda t: sum(1 for c in t if c.isdigit()) / (len(t) + 1e-5))
    feats["contraction_count"] = texts.apply(lambda t: len(re.findall(r"'(?:t|s|re|ve|ll|d|m)\b", t, re.IGNORECASE)))

    return feats
