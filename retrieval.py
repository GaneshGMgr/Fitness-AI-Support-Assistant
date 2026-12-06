
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_BM25_STOPWORDS = {
    "a", "about", "an", "and", "are", "at", "be", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "the", "this", "to", "we", "what", "when", "where", "which", "who",
    "with", "you",
    "aaitabar", "baje", "bata", "cha", "chha", "ho", "kaha", "kati",
    "khulcha", "ko", "ma", "milcha", "mero", "parcha", "parchha", "ra",
    "samma", "tapai", "tirna", "छ", "कति", "के", "को", "मा", "र",
    "हो", "कहाँ", "कुन", "म", "लाई", "पनि", "भनेको", "सुनेको",
    "थिएँ", "थिए",
}

_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "aaitabar": ("sunday",),
    "banda": ("closed",),
    "baje": ("time",),
    "cha": ("is",),
    "chha": ("is",),
    "chhaina": ("no", "not"),
    "kaha": ("where",),
    "kati": ("price", "cost"),
    "khulcha": ("open",),
    "milcha": ("accept", "allow"),
    "parcha": ("price", "cost"),
    "parchha": ("price", "cost"),
    "samma": ("until",),
    "sakha": ("branch",),
    "tirna": ("pay",),
    "weekdays": ("monday", "friday"),
    "महिनाको": ("महिना",),
    "आइतबार": ("sunday",),
    "अन्तिम": ("last",),
    "बालुवाटार": ("baluwatar",),
    "बेच्नुहुन्छ": ("sell",),
    "बजे": ("time",),
    "भर्ना": ("join", "membership"),
    "मङ्गलबार": ("tuesday",),
    "मिल्छ": ("allow",),
    "तिर्न": ("pay",),
    "किस्तामा": ("installment", "payment"),
    "गर्भवती": ("pregnant",),
    "झम्सिखेलमा": ("jhamsikhel",),
    "खुल्छ": ("open", "opening", "hours"),
    "कक्षा": ("class",),
    "कुन": ("which",),
    "छैन": ("no", "not"),
    "छोरा": ("son",),
    "निःशुल्क": ("free",),
    "पहिलो": ("first",),
    "परीक्षण": ("trial",),
    "प्रवेश": ("entry",),
    "प्रिमियम": ("premium",),
    "प्रोटिन": ("protein",),
    "पाउडर": ("powder",),
    "मासिक": ("monthly",),
    "शाखा": ("branch",),
    "शाखामा": ("branch",),
    "शुल्क": ("fee", "price"),
    "सदस्यता": ("membership",),
    "सौना": ("sauna",),
    "दर्ता": ("registration",),
    "बन्द": ("closed",),
    "दिन": ("day",),
    "वर्षको": ("age",),
    "योग": ("yoga",),
    "जिम": ("gym",),
}

_MEMBERSHIP_TERMS: set[str] = {"membership", "member"}
_PRICING_INTENT_TERMS: set[str] = {
    "much", "price", "prices", "pricing", "cost", "kati", "parcha", "parchha",
}
_PRICING_HEADING_TERMS: tuple[str, ...] = ("plan", "comparison")

DEFAULT_MIN_SIGNAL_THRESHOLD = 0.284231
_CANDIDATE_CONTEXT_STOPWORDS = {
    "hi",
    "hello",
    "looking",
    "probably",
    "m",
    "\u091b\u0941",
    "\u0917\u0930\u094d\u0928",
    "\u092e\u093f\u0932\u094d\u091b",
}
_CANDIDATE_MIN_CONCEPT_MATCHES = 2
_CANDIDATE_MIN_CONCEPT_COVERAGE = 0.5


class LocalRetriever:
    def __init__(
        self,
        kb_dir="kb",
        min_signal_threshold=DEFAULT_MIN_SIGNAL_THRESHOLD,
    ):
        self.kb_dir = Path(kb_dir)
        self.min_signal_threshold = min_signal_threshold
        self.chunks: list[dict[str, str]] = []
        self.chunk_index_texts: list[str] = []

        self._load_documents()

        if not self.chunks:
            raise ValueError(f"No KB documents found in {self.kb_dir}")

        self.tokenized_chunks = [
            self._tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            lowercase=True,
            sublinear_tf=True,
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            [chunk["text"] for chunk in self.chunks]
        )
        self.ranking_bm25 = BM25Okapi([
            self._tokenize(text) for text in self.chunk_index_texts
        ])
        self.ranking_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            lowercase=True,
            sublinear_tf=True,
        )
        self.ranking_tfidf_matrix = self.ranking_vectorizer.fit_transform(
            self.chunk_index_texts
        )

    @staticmethod
    def _raw_tokens(text):
        tokens = []
        current = []
        for character in text.casefold():
            category = unicodedata.category(character)[0]
            if category in {"L", "M", "N"} or character == "_":
                current.append(
                    str(unicodedata.digit(character))
                    if category == "N" and character.isdecimal()
                    else character
                )
            elif current:
                tokens.append("".join(current))
                current = []
        if current:
            tokens.append("".join(current))
        return tokens

    @classmethod
    def _tokenize(cls, text):
        return [
            token
            for token in cls._raw_tokens(text)
            if token not in _BM25_STOPWORDS
        ]

    @classmethod
    def _query_concepts(cls, raw_tokens):
        concepts = []
        for token in raw_tokens:
            terms = set(cls._tokenize(token))
            terms.update(
                cls._tokenize(" ".join(_QUERY_ALIASES.get(token, ())))
            )
            if terms and terms not in concepts:
                concepts.append(terms)
        return concepts

    @classmethod
    def _candidate_query_concepts(cls, query, raw_tokens):
        proper_name_tokens = {
            match.group().casefold()
            for match in re.finditer(r"\b[A-Z][a-z]+\b", query)
        }
        first_word = re.match(r"\W*([A-Za-z]+)", query)
        if first_word:
            proper_name_tokens.discard(first_word.group(1).casefold())

        focused_tokens = [
            token
            for token in raw_tokens
            if (
                token not in proper_name_tokens
                and token not in _CANDIDATE_CONTEXT_STOPWORDS
                and not token.isdecimal()
            )
        ]
        return cls._query_concepts(focused_tokens)

    def _load_documents(self):
        for path in sorted(self.kb_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8").strip()

            if not content:
                continue

            document_title = next(
                (
                    line.lstrip("#").strip()
                    for line in content.splitlines()
                    if line.startswith("# ")
                ),
                "",
            )
            sections = self._split_sections(content)

            for section_index, section in enumerate(sections):
                section = section.strip()

                if section:
                    self.chunks.append({
                        "doc_id": path.name,
                        "chunk_id": f"{path.stem}_{section_index}",
                        "text": section,
                    })
                    self.chunk_index_texts.append(
                        f"{document_title}\n{section}"
                        if document_title
                        else section
                    )

    @classmethod
    def _ranking_query_terms(
        cls,
        raw_tokens: list[str],
        query_concepts: list[set[str]],
    ) -> tuple[str, ...]:
        query_terms = {
            term for concept in query_concepts for term in concept
        }
        has_membership_context = bool(query_terms & _MEMBERSHIP_TERMS)
        has_pricing_intent = bool(
            set(raw_tokens) & _PRICING_INTENT_TERMS
            or query_terms & {"price", "cost", "pricing"}
        )
        if has_membership_context and has_pricing_intent:
            return _PRICING_HEADING_TERMS
        return ()

    @staticmethod
    def _split_sections(content):
        """
        Split at Markdown headings while keeping tables together.
        Small documents remain intact.
        """
        sections = []
        current = []

        for line in content.splitlines():
            if line.startswith("#") and current:
                sections.append("\n".join(current))
                current = []

            current.append(line)

        if current:
            sections.append("\n".join(current))

        return sections

    def _search(self, query, top_k, min_signal_threshold):
        if not 0 <= min_signal_threshold <= 1:
            raise ValueError("min_signal_threshold must be between 0 and 1")

        raw_tokens = self._raw_tokens(query)
        expansions = [
            alias
            for token in raw_tokens
            for alias in _QUERY_ALIASES.get(token, ())
        ]
        query_concepts = self._query_concepts(raw_tokens)
        candidate_concepts = self._candidate_query_concepts(query, raw_tokens)
        tokens = list(dict.fromkeys(
            term for concept in query_concepts for term in concept
        ))

        if not tokens:
            return []

        bm25_scores = self.bm25.get_scores(tokens)
        expanded_query = " ".join([query, *expansions])
        query_vector = self.vectorizer.transform([expanded_query])
        signal_char_scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        bm25_best_index = int(bm25_scores.argmax())
        bm25_max = max(0.0, float(bm25_scores[bm25_best_index]))
        best_chunk_tokens = set(self.tokenized_chunks[bm25_best_index])
        term_coverage = sum(
            bool(concept & best_chunk_tokens) for concept in query_concepts
        ) / len(query_concepts)
        bm25_signal = (bm25_max / (1 + bm25_max)) * term_coverage
        char_signal = float(signal_char_scores.max())

        heading_terms = self._ranking_query_terms(raw_tokens, query_concepts)
        if heading_terms:
            ranking_tokens = list(dict.fromkeys([*tokens, *heading_terms]))
            ranking_bm25_scores = self.ranking_bm25.get_scores(ranking_tokens)
            ranking_query = " ".join([expanded_query, *heading_terms])
            ranking_vector = self.ranking_vectorizer.transform([ranking_query])
            ranking_char_scores = cosine_similarity(
                ranking_vector,
                self.ranking_tfidf_matrix,
            ).flatten()
        else:
            ranking_bm25_scores = bm25_scores
            ranking_char_scores = signal_char_scores

        # Reciprocal Rank Fusion combines two ranking systems.
        bm25_order = ranking_bm25_scores.argsort()[::-1]
        char_order = ranking_char_scores.argsort()[::-1]

        combined_scores = {}

        for rank, index in enumerate(bm25_order):
            combined_scores[index] = (
                combined_scores.get(index, 0)
                + 1 / (60 + rank + 1)
            )

        for rank, index in enumerate(char_order):
            combined_scores[index] = (
                combined_scores.get(index, 0)
                + 1 / (60 + rank + 1)
            )

        ranked = sorted(
            combined_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        candidate_signal = 0.0
        if candidate_concepts:
            for index, _ in ranked[:min(top_k, 5)]:
                candidate_chunk_tokens = set(self.tokenized_chunks[index])
                matched_concepts = sum(
                    bool(concept & candidate_chunk_tokens)
                    for concept in candidate_concepts
                )
                coverage = matched_concepts / len(candidate_concepts)
                if (
                    matched_concepts < _CANDIDATE_MIN_CONCEPT_MATCHES
                    or coverage < _CANDIDATE_MIN_CONCEPT_COVERAGE
                ):
                    continue

                candidate_bm25 = max(
                    0.0,
                    float(ranking_bm25_scores[index]),
                )
                candidate_signal = max(
                    candidate_signal,
                    candidate_bm25 / (1 + candidate_bm25) * coverage,
                )

        if (
            bm25_signal < min_signal_threshold
            and char_signal < min_signal_threshold
            and candidate_signal < min_signal_threshold
        ):
            return []

        results = []

        for index, score in ranked[:top_k]:
            chunk = self.chunks[index]

            results.append({
                **chunk,
                "score": round(score, 6),
                "bm25_score": round(float(ranking_bm25_scores[index]), 4),
                "char_score": round(float(ranking_char_scores[index]), 4),
                "bm25_signal": round(bm25_signal, 6),
                "char_signal": round(char_signal, 6),
                "candidate_signal": round(candidate_signal, 6),
            })

        return results

    def search(self, query, top_k=5, min_signal_threshold=None):
        threshold = (
            self.min_signal_threshold
            if min_signal_threshold is None
            else min_signal_threshold
        )
        return self._search(query, top_k, threshold)


if __name__ == "__main__":
    retriever = LocalRetriever()

    test_queries = [
        "How much does the Plus membership cost monthly?",
        "Plus membership ko monthly kati parcha?",
        "प्लस सदस्यताको मासिक शुल्क कति हो?",
        "What is the registration fee?",
        "Jhamsikhel ma Premium kati parcha?",
    ]

    for query in test_queries:
        print(f"\nQUERY: {query}")

        for result in retriever.search(query, top_k=3):
            print(
                f"  {result['doc_id']} | "
                f"score={result['score']} | "
                f"{result['text'][:180].replace(chr(10), ' ')}"
            )
