import re
import numpy as np
import pandas as pd

STOPWORDS_AND_FUNCTION_WORDS = {
    # Pronouns & Determiners
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 'yourself',
    'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'whose',
    'this', 'that', 'these', 'those', 'a', 'an', 'the', 'each', 'every', 'either', 'neither',
    'some', 'any', 'no', 'none', 'all', 'both', 'half', 'several', 'many', 'much', 'few', 'little',
    'more', 'most', 'less', 'least', 'other', 'another', 'such', 'same', 'own',
    # Auxiliaries & Modals
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
    # Prepositions & Particles
    'about', 'above', 'across', 'after', 'against', 'along', 'among', 'around', 'at', 'before',
    'behind', 'below', 'beneath', 'beside', 'between', 'beyond', 'by', 'despite', 'down', 'during',
    'except', 'for', 'from', 'in', 'inside', 'into', 'like', 'near', 'of', 'off', 'on', 'onto',
    'out', 'outside', 'over', 'past', 'regarding', 'since', 'through', 'throughout', 'to', 'toward',
    'under', 'underneath', 'until', 'up', 'upon', 'with', 'within', 'without', 'via', 'per',
    # Conjunctions & Discourse Connectives (High Authorship Signal!)
    'and', 'but', 'or', 'nor', 'for', 'yet', 'so', 'because', 'although', 'though', 'even',
    'while', 'whereas', 'if', 'unless', 'whether', 'when', 'whenever', 'where', 'wherever',
    'once', 'until', 'as', 'than', 'then', 'therefore', 'thus', 'hence', 'however', 'moreover',
    'furthermore', 'nevertheless', 'nonetheless', 'meanwhile', 'conversely', 'consequently',
    'additionally', 'specifically', 'notably', 'crucially', 'essentially', 'importantly',
    'interestingly', 'ultimately', 'overall', 'finally', 'first', 'second', 'third',
    'instead', 'otherwise', 'similarly', 'likewise', 'indeed', 'in fact', 'for example',
    # Adverbs of Frequency / Degree / Hedging
    'very', 'quite', 'rather', 'somewhat', 'too', 'enough', 'just', 'only', 'simply', 'merely',
    'often', 'usually', 'typically', 'generally', 'frequently', 'rarely', 'seldom', 'always', 'never',
    'sometimes', 'occasionally', 'largely', 'primarily', 'mainly', 'mostly', 'not', 'also', 'still',
    'already', 'yet', 'again', 'further', 'here', 'there', 'now', 'well', 'how', 'why'
}

FORMAL_TRANSITIONS = {
    'however', 'moreover', 'furthermore', 'nevertheless', 'nonetheless', 'consequently',
    'therefore', 'thus', 'hence', 'additionally', 'specifically', 'notably', 'crucially',
    'essentially', 'importantly', 'ultimately', 'conversely', 'meanwhile', 'accordingly'
}

HEDGING_WORDS = {
    'may', 'might', 'could', 'would', 'often', 'typically', 'generally', 'usually',
    'sometimes', 'potentially', 'likely', 'perhaps', 'possibly', 'tend', 'tends', 'appear', 'appears'
}

def to_word_shape(text: str) -> str:
    """
    Converts text into pure orthographic word shapes, stripping topic semantics completely.
    Example: 'GPT-5 uses em-dashes.' -> 'XXX-d xxxx xx-xxxxxx .'
    """
    tokens = re.findall(r"[A-Za-z0-9]+|[^\w\s]", str(text))
    shapes = []
    for tok in tokens:
        if len(tok) == 1 and not tok.isalnum():
            shapes.append(tok)
        else:
            # Map characters to shape classes and collapse consecutive repeats > 3
            s = []
            for ch in tok:
                if ch.isupper():
                    s.append("X")
                elif ch.islower():
                    s.append("x")
                elif ch.isdigit():
                    s.append("d")
                else:
                    s.append(ch)
            shape = "".join(s)
            shape = re.sub(r"x{4,}", "xxxx", shape)
            shape = re.sub(r"X{4,}", "XXXX", shape)
            shape = re.sub(r"d{4,}", "dddd", shape)
            shapes.append(shape)
    return " ".join(shapes)

def to_function_text(text: str) -> str:
    """
    Retains ONLY topic-neutral function words, pronouns, auxiliaries, discourse connectors,
    and key punctuation markers, masking content words as <C>.
    """
    tokens = re.findall(r"[A-Za-z'\u2019]+|[.,;:!?\u2014\u2013()\"]", str(text))
    kept = []
    for tok in tokens:
        low = tok.lower().replace("\u2019", "'")
        if not tok.isalnum() and len(tok) == 1:
            kept.append(tok)
        elif low in STOPWORDS_AND_FUNCTION_WORDS or "'" in low:
            kept.append(low)
        else:
            kept.append("_C_")
    return " ".join(kept)

def extract_forensic_stylometry_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts 40+ dense non-topical forensic stylometric & typographic features:
    1. Typography & Unicode signatures (spaced vs unspaced em-dash, curly vs straight quotes)
    2. Punctuation densities per 1,000 characters
    3. Sentence length distribution & syntactic burstiness (mean, std, min, max, CV)
    4. Vocabulary richness (TTR, Guiraud Root TTR, Hapax ratio, long/short word ratios)
    5. Discourse & hedging profiles (formal transitions, passive hedging, contractions)
    """
    feats = pd.DataFrame(index=df.index)
    texts = df["text"].fillna("").astype(str)

    char_lens = texts.str.len().clip(lower=1)
    scale = 1000.0 / char_lens

    # 1. Exact Forensic Typography (Discovered in forensic_eda.py!)
    em_unsp_cnt = texts.apply(lambda t: len(re.findall(r"\S\u2014\S", t)))
    em_sp_cnt = texts.apply(lambda t: t.count(" \u2014 "))
    em_any_cnt = texts.apply(lambda t: t.count("\u2014"))
    en_dash_cnt = texts.apply(lambda t: t.count("\u2013"))

    smart_ap_cnt = texts.apply(lambda t: t.count("\u2019") + t.count("\u2018"))
    straight_ap_cnt = texts.apply(lambda t: t.count("'"))
    smart_dq_cnt = texts.apply(lambda t: t.count("\u201c") + t.count("\u201d"))
    straight_dq_cnt = texts.apply(lambda t: t.count('"'))

    feats["has_em_unspaced"] = (em_unsp_cnt > 0).astype(float)
    feats["has_em_spaced"] = (em_sp_cnt > 0).astype(float)
    feats["has_smart_ap"] = (smart_ap_cnt > 0).astype(float)
    feats["has_straight_ap"] = (straight_ap_cnt > 0).astype(float)
    feats["has_smart_dq"] = (smart_dq_cnt > 0).astype(float)
    feats["has_straight_dq"] = (straight_dq_cnt > 0).astype(float)

    feats["em_unspaced_density"] = em_unsp_cnt * scale
    feats["em_spaced_density"] = em_sp_cnt * scale
    feats["em_any_density"] = em_any_cnt * scale
    feats["en_dash_density"] = en_dash_cnt * scale
    feats["smart_ap_density"] = smart_ap_cnt * scale
    feats["straight_ap_density"] = straight_ap_cnt * scale
    feats["smart_dq_density"] = smart_dq_cnt * scale
    feats["straight_dq_density"] = straight_dq_cnt * scale

    # Quote style preference ratios (pure style invariant!)
    total_ap = (smart_ap_cnt + straight_ap_cnt).clip(lower=1)
    total_dq = (smart_dq_cnt + straight_dq_cnt).clip(lower=1)
    feats["smart_ap_share"] = smart_ap_cnt / total_ap
    feats["smart_dq_share"] = smart_dq_cnt / total_dq

    # 2. Classic Punctuation Densities (per 1k chars)
    feats["colon_density"] = texts.apply(lambda t: t.count(":")) * scale
    feats["semicolon_density"] = texts.apply(lambda t: t.count(";")) * scale
    feats["comma_density"] = texts.apply(lambda t: t.count(",")) * scale
    feats["period_density"] = texts.apply(lambda t: t.count(".")) * scale
    feats["question_density"] = texts.apply(lambda t: t.count("?")) * scale
    feats["exclamation_density"] = texts.apply(lambda t: t.count("!")) * scale
    feats["parentheses_density"] = texts.apply(lambda t: t.count("(") + t.count(")")) * scale
    feats["hyphen_density"] = texts.apply(lambda t: t.count("-")) * scale
    feats["clause_delimiter_density"] = (
        feats["comma_density"] + feats["semicolon_density"] + feats["colon_density"] + feats["em_any_density"]
    )

    # 3. Lexical & Word Statistics
    words_list = texts.apply(lambda t: re.findall(r"\b[a-zA-Z0-9'\u2019-]+\b", t))
    word_counts = words_list.apply(len).clip(lower=1)

    feats["char_length"] = char_lens
    feats["word_count"] = word_counts
    feats["avg_word_length"] = words_list.apply(lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0)
    feats["word_len_std"] = words_list.apply(lambda ws: float(np.std([len(w) for w in ws])) if ws else 0.0)
    feats["long_word_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if len(w) >= 9) / len(ws))
    feats["short_word_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if len(w) <= 3) / len(ws))

    # Vocabulary richness
    def vocab_stats(ws):
        low = [w.lower() for w in ws]
        counts = {}
        for w in low:
            counts[w] = counts.get(w, 0) + 1
        n = len(low)
        v = len(counts)
        hapax = sum(1 for c in counts.values() if c == 1)
        return v / n, v / np.sqrt(n), hapax / n

    vstats = words_list.apply(vocab_stats)
    feats["type_token_ratio"] = vstats.apply(lambda x: x[0])
    feats["guiraud_root_ttr"] = vstats.apply(lambda x: x[1])
    feats["hapax_ratio"] = vstats.apply(lambda x: x[2])

    # 4. Morphological & Discourse Markers
    feats["stopword_ratio"] = words_list.apply(
        lambda ws: sum(1 for w in ws if w.lower().replace("\u2019", "'") in STOPWORDS_AND_FUNCTION_WORDS) / len(ws)
    )
    feats["adverb_ly_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if w.lower().endswith("ly")) / len(ws))
    feats["transition_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if w.lower() in FORMAL_TRANSITIONS) / len(ws))
    feats["hedging_ratio"] = words_list.apply(lambda ws: sum(1 for w in ws if w.lower() in HEDGING_WORDS) / len(ws))
    feats["contraction_density"] = texts.apply(
        lambda t: len(re.findall(r"['\u2019](?:t|s|re|ve|ll|d|m)\b", t, re.IGNORECASE))
    ) * scale

    # 5. Sentence Cadence & Burstiness
    def sentence_stats(t):
        sents = [s.strip() for s in re.split(r"[.!?]+", t) if len(s.strip()) > 0]
        if not sents:
            return 1, 0.0, 0.0, 0.0, 0.0, 0.0
        w_lens = [max(1, len(s.split())) for s in sents]
        mean_l = float(np.mean(w_lens))
        std_l = float(np.std(w_lens))
        cv_l = std_l / (mean_l + 1e-5)
        max_l = float(np.max(w_lens))
        min_l = float(np.min(w_lens))
        # Sentence openings with transition/conjunction
        open_hit = sum(
            1 for s in sents
            if s.split()[0].lower().strip(",;:\"'([{\u201c\u2018") in FORMAL_TRANSITIONS.union({"and", "but", "so", "yet", "however"})
        ) / len(sents)
        return len(sents), mean_l, std_l, cv_l, max_l - min_l, open_hit

    sstats = texts.apply(sentence_stats)
    feats["sentence_count"] = sstats.apply(lambda x: x[0])
    feats["avg_sentence_words"] = sstats.apply(lambda x: x[1])
    feats["sentence_len_std"] = sstats.apply(lambda x: x[2])
    feats["sentence_burstiness_cv"] = sstats.apply(lambda x: x[3])
    feats["sentence_len_range"] = sstats.apply(lambda x: x[4])
    feats["transition_opening_ratio"] = sstats.apply(lambda x: x[5])

    # 6. Casing & Numeric Signatures
    feats["upper_char_ratio"] = texts.apply(lambda t: sum(1 for c in t if c.isupper())) / char_lens
    feats["digit_ratio"] = texts.apply(lambda t: sum(1 for c in t if c.isdigit())) / char_lens

    return feats.fillna(0.0)
