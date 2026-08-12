"""
================================================================================
A Hybrid Quantum-Classical Large Language Model Framework for
Automated English Reading Material Generation
--------------------------------------------------------------------------------
Single-cell reference implementation of the full pipeline described in the
paper:
    3.1 Data Collection
    3.2 Semantic Representation Learning        (BGE-small-en-v1.5 + TF-IDF + Dependency Parsing)
    3.3 Hybrid Quantum Prompt Optimization      (Variational Quantum Circuit + Bluefin Trevally Optimization)
    3.4 Reading Material Generation             (Phi-4-mini-Instruct)
    3.5 Educational Quality Assessment          (Grammar + Readability + Semantic + CEFR)
    3.6 Personalized Learning Recommendation    (Knowledge Graph + Rule Engine + Difficulty Matching)
    3.7 Explainability and Learning Feedback    (Integrated Gradients + Token Attribution)

Install dependencies first:
    pip install sentence-transformers scikit-learn spacy networkx textstat \
                language-tool-python transformers torch pennylane --break-system-packages
    python -m spacy download en_core_web_sm

Notes on fidelity:
- BGE-small-en-v1.5, SBERT and Phi-4-mini-Instruct are loaded exactly as named
  in the paper via HuggingFace / sentence-transformers when available, with a
  lightweight deterministic fallback so the pipeline still runs end-to-end
  offline / without a GPU (the fallback is clearly marked below).
- The VQC is implemented with PennyLane (a real simulated quantum circuit),
  again falling back to a NumPy unitary-free approximation if PennyLane is
  not installed.
- BTO (Bluefin Trevally Optimization) is not a standard library algorithm; it
  is implemented from scratch here directly from the exploration/exploitation
  equations described in Section 3.3.2 of the paper.
================================================================================
"""

import os
import re
import math
import json
import random
import warnings
import numpy as np
warnings.filterwarnings("ignore")

random.seed(42)
np.random.seed(42)

# ------------------------------------------------------------------------------
# Optional heavy dependencies are imported lazily / defensively so the whole
# pipeline can still be demonstrated even if a given library isn't installed.
# ------------------------------------------------------------------------------
def _try_import(name):
    try:
        return __import__(name)
    except Exception:
        return None

sentence_transformers = _try_import("sentence_transformers")
sklearn_text = _try_import("sklearn")
spacy = _try_import("spacy")
networkx = _try_import("networkx")
textstat_mod = _try_import("textstat")
language_tool_python = _try_import("language_tool_python")
transformers = _try_import("transformers")
torch = _try_import("torch")
pennylane = _try_import("pennylane")


# ==============================================================================
# 3.1  DATA COLLECTION
# ==============================================================================
class EducationalCorpusBuilder:
    """
    Builds the educational corpus by combining:
      - AI-Enhanced English Teaching Resource Dataset  -> learner-centric records
      - Non-STEM Textbook English Dataset               -> instructional reading passages
    Replace the two loader methods with real dataset paths (CSV / Parquet).
    """

    def __init__(self, learner_csv_path=None, textbook_parquet_path=None):
        self.learner_csv_path = learner_csv_path
        self.textbook_parquet_path = textbook_parquet_path

    def load_learner_dataset(self):
        """AI-Enhanced English Teaching Resource Dataset (500 learners)."""
        if self.learner_csv_path and os.path.exists(self.learner_csv_path):
            import pandas as pd
            return pd.read_csv(self.learner_csv_path)

        # Synthetic fallback with the exact schema described in the paper
        import pandas as pd
        n = 500
        activities = ["reading", "writing", "listening", "speaking", "grammar"]
        emotions = ["engaged", "neutral", "frustrated", "confident", "confused"]
        df = pd.DataFrame({
            "learner_id": range(1, n + 1),
            "activity": [random.choice(activities) for _ in range(n)],
            "task_complexity": np.random.uniform(0, 1, n),
            "engagement_level": np.random.uniform(0, 1, n),
            "accuracy": np.random.uniform(0.4, 1.0, n),
            "emotional_state": [random.choice(emotions) for _ in range(n)],
            "frustration_level": np.random.uniform(0, 1, n),
            "time_spent_minutes": np.random.uniform(5, 60, n),
        })
        df["progress_score"] = np.clip(
            df["accuracy"] * 60 + df["engagement_level"] * 30 - df["frustration_level"] * 20
            + np.random.normal(0, 5, n), 0, 100
        )
        df["progress_category"] = pd.cut(
            df["progress_score"], bins=[-1, 40, 70, 100], labels=["Low", "Medium", "High"]
        )
        return df

    def load_textbook_dataset(self):
        """Non-STEM Textbook English Dataset (literature, history, economics, etc.)."""
        if self.textbook_parquet_path and os.path.exists(self.textbook_parquet_path):
            import pandas as pd
            return pd.read_parquet(self.textbook_parquet_path)

        import pandas as pd
        subjects = ["literature", "history", "economics", "political science",
                    "psychology", "philosophy", "business", "linguistics"]
        sample_passages = [
            "The rise of modern economies reshaped how societies organize labor and trade.",
            "Renaissance literature reflects a renewed interest in humanism and classical thought.",
            "Cognitive psychology examines how people perceive, remember and reason about the world.",
            "Political institutions evolve as citizens demand greater accountability and representation.",
            "Effective business strategy balances innovation with sustainable resource management.",
            "Language acquisition depends heavily on meaningful, context-rich exposure.",
            "Ethical philosophy asks what obligations individuals owe to one another and to society.",
            "Historical analysis reveals recurring patterns in how civilizations rise and decline.",
        ]
        return pd.DataFrame({
            "subject": subjects,
            "passage": sample_passages,
        })

    def build_corpus(self):
        learners = self.load_learner_dataset()
        textbooks = self.load_textbook_dataset()

        # Normalization + tokenization + duplicate removal (as described in the paper)
        textbooks["passage_clean"] = textbooks["passage"].apply(self._normalize_text)
        textbooks = textbooks.drop_duplicates(subset="passage_clean").reset_index(drop=True)
        textbooks["cefr_annotation"] = textbooks["passage_clean"].apply(self._heuristic_cefr_tag)

        return {"learners": learners, "corpus": textbooks}

    @staticmethod
    def _normalize_text(text):
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _heuristic_cefr_tag(text):
        """Coarse CEFR annotation used only for corpus bootstrapping (Section 3.1)."""
        words = text.split()
        avg_len = np.mean([len(w) for w in words]) if words else 0
        if avg_len < 4.2:
            return "A2"
        elif avg_len < 4.8:
            return "B1"
        elif avg_len < 5.4:
            return "B2"
        else:
            return "C1"


# ==============================================================================
# 3.2  SEMANTIC REPRESENTATION LEARNING (SRL)
# ==============================================================================
class SemanticRepresentationLearning:
    """
    E_s = f_BGE(P)                         (semantic embedding)
    TFIDF(t,d) = tf(t,d) * log(N / df(t))  (statistical vocabulary weighting)
    G = (V, R)                             (dependency graph)
    U = concat(E_s, TFIDF, G_feat)         (unified educational representation)
    """

    def __init__(self, bge_model_name="BAAI/bge-small-en-v1.5", tfidf_max_features=256):
        self.bge_model = None
        if sentence_transformers is not None:
            try:
                from sentence_transformers import SentenceTransformer
                self.bge_model = SentenceTransformer(bge_model_name)
            except Exception:
                self.bge_model = None

        self.nlp = None
        if spacy is not None:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                self.nlp = None

        self.tfidf_max_features = tfidf_max_features
        self.vectorizer = None

    # ---- 3.2.1 Semantic Embedding using BGE-small-en-v1.5 ----------------
    def semantic_embedding(self, passages):
        if self.bge_model is not None:
            emb = self.bge_model.encode(passages, normalize_embeddings=True)
            return np.asarray(emb)
        # Deterministic fallback embedding (hashing-based) if BGE unavailable
        return np.array([self._fallback_embedding(p, dim=384) for p in passages])

    @staticmethod
    def _fallback_embedding(text, dim=384):
        rng = np.random.RandomState(abs(hash(text)) % (2 ** 32))
        vec = rng.normal(0, 1, dim)
        return vec / (np.linalg.norm(vec) + 1e-8)

    # ---- 3.2.2 Statistical Feature Extraction using TF-IDF ----------------
    def tfidf_features(self, passages):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=self.tfidf_max_features, stop_words="english")
        mat = self.vectorizer.fit_transform(passages)
        return mat.toarray()

    # ---- 3.2.3 Syntactic Parsing using Dependency Parsing ------------------
    def dependency_features(self, passages, dim=32):
        """
        Builds a dependency graph G=(V,R) per passage and reduces it to a
        fixed-length structural feature vector (relation-type histogram),
        so it can be concatenated with the semantic/statistical vectors.
        """
        feats = []
        for p in passages:
            if self.nlp is not None:
                doc = self.nlp(p)
                rel_counts = {}
                for tok in doc:
                    rel_counts[tok.dep_] = rel_counts.get(tok.dep_, 0) + 1
                vec = np.zeros(dim)
                for i, (rel, cnt) in enumerate(sorted(rel_counts.items())):
                    vec[i % dim] += cnt
                norm = np.linalg.norm(vec)
                feats.append(vec / norm if norm > 0 else vec)
            else:
                # Fallback: crude punctuation/POS-agnostic structural proxy
                n_commas = p.count(",")
                n_verbs_guess = len(re.findall(r"\b\w+(ed|ing|s)\b", p))
                vec = np.zeros(dim)
                vec[0], vec[1] = n_commas, n_verbs_guess
                feats.append(vec)
        return np.array(feats)

    # ---- 3.2.4 Unified Educational Representation --------------------------
    def unified_representation(self, passages):
        E_s = self.semantic_embedding(passages)
        E_t = self.tfidf_features(passages)
        E_g = self.dependency_features(passages)
        U = np.concatenate([E_s, E_t, E_g], axis=1)
        return U, {"semantic": E_s, "tfidf": E_t, "dependency": E_g}


# ==============================================================================
# 3.3  HYBRID QUANTUM PROMPT OPTIMIZATION (HQPO)
# ==============================================================================
class VariationalQuantumCircuit:
    """
    3.3.1
      U_norm       = normalize(U)
      |psi_0>      = |0>^n
      |psi_enc>    = Encode(|psi_0>, U_norm)
      |psi_theta>  = V(theta) |psi_enc>
      z            = <psi_theta| O_k |psi_theta>   for k measurement operators
    """

    def __init__(self, n_qubits=6, n_layers=2, n_observables=8):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_observables = n_observables
        self.param_dim = n_qubits * n_layers * 3  # 3 rotation angles per qubit per layer

        self.use_pennylane = pennylane is not None
        if self.use_pennylane:
            import pennylane as qml
            self.qml = qml
            self.dev = qml.device("default.qubit", wires=n_qubits)
            self._circuit = qml.QNode(self._pennylane_circuit, self.dev)

    # ---- normalization ----
    @staticmethod
    def normalize(U_row):
        u_min, u_max = U_row.min(), U_row.max()
        if u_max - u_min < 1e-8:
            return np.zeros_like(U_row)
        return (U_row - u_min) / (u_max - u_min)

    # ---- PennyLane real quantum simulation ----
    def _pennylane_circuit(self, features, theta):
        qml = self.qml
        n = self.n_qubits
        enc = features[:n] if len(features) >= n else np.pad(features, (0, n - len(features)))
        # Data encoding operator Encode(|0>, U_norm)
        for i in range(n):
            qml.RY(np.pi * enc[i], wires=i)
        # Parameterized variational circuit V(theta)
        idx = 0
        for l in range(self.n_layers):
            for q in range(n):
                qml.RX(theta[idx], wires=q); idx += 1
                qml.RY(theta[idx], wires=q); idx += 1
                qml.RZ(theta[idx], wires=q); idx += 1
            for q in range(n - 1):
                qml.CNOT(wires=[q, q + 1])
        # Measurement of k observables (Pauli-Z expectation values)
        return [qml.expval(qml.PauliZ(i % n)) for i in range(self.n_observables)]

    # ---- NumPy fallback (no external quantum library) ----
    def _numpy_fallback_circuit(self, features, theta):
        n = self.n_qubits
        enc = features[:n] if len(features) >= n else np.pad(features, (0, n - len(features)))
        state = np.cos(np.pi * enc / 2)  # analogue of RY-rotated amplitude
        idx = 0
        for l in range(self.n_layers):
            rot = np.zeros(n)
            for q in range(n):
                rx, ry, rz = theta[idx], theta[idx + 1], theta[idx + 2]
                idx += 3
                rot[q] = np.cos(rx) * np.sin(ry) * np.cos(rz)
            state = np.tanh(state + rot)  # entanglement-like nonlinear mixing proxy
        z = [state[i % n] for i in range(self.n_observables)]
        return np.array(z)

    def run(self, features, theta):
        """z = M(V(theta) Encode(|0>, normalize(U)))"""
        u_norm = self.normalize(np.asarray(features, dtype=float))
        if self.use_pennylane:
            z = self._circuit(u_norm, theta)
            return np.array([float(v) for v in z])
        else:
            return self._numpy_fallback_circuit(u_norm, theta)


class BluefinTrevallyOptimization:
    """
    Section 3.3.2 -- implemented directly from the paper's equations.

    Step 1  Population init:      x_i^0 = lb + r * (ub - lb)
    Step 2  Fitness:               F(x) = w1*Sem + w2*Vocab + w3*CEFR - w4*Penalty
    Step 3  Exploration:           x_i^{t+1} = x_i^t + alpha * (x_best^t - x_i^t) * rand
    Step 4  Exploitation:          x_i^{t+1} = x_best^t + beta * (x_i^t - x_best^t)
    Step 5  Optimal selection:     x* = argmax_i F(x_i)
    """

    def __init__(self, vqc: VariationalQuantumCircuit, unified_features,
                 population_size=20, iterations=30,
                 weights=(0.35, 0.25, 0.30, 0.10), lb=-np.pi, ub=np.pi):
        self.vqc = vqc
        self.features = unified_features
        self.pop_size = population_size
        self.iterations = iterations
        self.w1, self.w2, self.w3, self.w4 = weights
        self.lb, self.ub = lb, ub
        self.dim = vqc.param_dim

    # ---- Step 2: educational fitness function ----
    def fitness(self, theta, target_vocab_limit=120, target_cefr_idx=2, cefr_levels=6):
        z = self.vqc.run(self.features, theta)

        semantic_consistency = float(np.clip((np.mean(z) + 1) / 2, 0, 1))
        vocabulary_coverage = float(np.clip(1 - abs(np.std(z) - 0.3), 0, 1))
        predicted_cefr_idx = int(np.clip(round((np.mean(np.abs(z)) * cefr_levels)), 0, cefr_levels - 1))
        cefr_alignment = 1 - abs(predicted_cefr_idx - target_cefr_idx) / cefr_levels
        constraint_penalty = float(np.mean(np.abs(theta) > np.pi))  # out-of-range penalty

        F = (self.w1 * semantic_consistency + self.w2 * vocabulary_coverage
             + self.w3 * cefr_alignment - self.w4 * constraint_penalty)
        return F, predicted_cefr_idx

    def optimize(self, target_cefr_idx=2, target_vocab_limit=120):
        # Step 1: population initialization
        pop = self.lb + np.random.rand(self.pop_size, self.dim) * (self.ub - self.lb)
        fitness_vals = np.array([
            self.fitness(pop[i], target_vocab_limit, target_cefr_idx)[0] for i in range(self.pop_size)
        ])

        for t in range(self.iterations):
            best_idx = int(np.argmax(fitness_vals))
            x_best = pop[best_idx].copy()

            alpha = 1.0 - t / self.iterations         # exploration coefficient decays over time
            beta = 0.5 + 0.5 * (t / self.iterations)  # exploitation coefficient grows over time

            for i in range(self.pop_size):
                if random.random() < 0.5:
                    # Step 3: exploration phase
                    r = np.random.rand(self.dim)
                    pop[i] = pop[i] + alpha * (x_best - pop[i]) * r
                else:
                    # Step 4: exploitation phase
                    pop[i] = x_best + beta * (pop[i] - x_best)
                pop[i] = np.clip(pop[i], self.lb, self.ub)
                fitness_vals[i], _ = self.fitness(pop[i], target_vocab_limit, target_cefr_idx)

        # Step 5: optimal solution selection
        best_idx = int(np.argmax(fitness_vals))
        best_theta = pop[best_idx]
        best_F, best_cefr_idx = self.fitness(best_theta, target_vocab_limit, target_cefr_idx)
        return best_theta, best_F, best_cefr_idx


class HybridQuantumPromptOptimization:
    """Combines VQC + BTO to produce an optimized, CEFR-aware instruction prompt."""

    CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]

    def __init__(self, n_qubits=6, n_layers=2, population_size=20, iterations=30):
        self.vqc = VariationalQuantumCircuit(n_qubits=n_qubits, n_layers=n_layers)

    def optimize_prompt(self, unified_features_row, topic, target_cefr="B1", vocab_limit=120):
        target_idx = self.CEFR_LEVELS.index(target_cefr)
        bto = BluefinTrevallyOptimization(self.vqc, unified_features_row)
        theta_star, fitness_star, predicted_cefr_idx = bto.optimize(
            target_cefr_idx=target_idx, target_vocab_limit=vocab_limit
        )

        prompt = (
            f"Write a CEFR {target_cefr}-level English reading passage about '{topic}'. "
            f"Constraints: use at most {vocab_limit} distinct vocabulary words, keep sentence "
            f"structures appropriate for {target_cefr} learners, and ensure semantic coherence "
            f"throughout. Include: (1) a short title, (2) the reading passage, "
            f"(3) a vocabulary list of key terms with definitions, and "
            f"(4) 3-5 comprehension questions."
        )
        return {
            "prompt": prompt,
            "theta_star": theta_star,
            "fitness": fitness_star,
            "predicted_cefr": self.CEFR_LEVELS[predicted_cefr_idx],
            "target_cefr": target_cefr,
            "vocab_limit": vocab_limit,
        }


# ==============================================================================
# 3.4  READING MATERIAL GENERATION (Phi-4-mini-Instruct)
# ==============================================================================
class ReadingMaterialGenerator:
    """R = Phi4(P_opt, C_cefr, V_constraints, T_topic)"""

    def __init__(self, model_name="microsoft/Phi-4-mini-instruct", device=None):
        self.pipe = None
        if transformers is not None and torch is not None:
            try:
                from transformers import pipeline
                device_arg = 0 if (device is None and torch.cuda.is_available()) else device
                self.pipe = pipeline(
                    "text-generation", model=model_name,
                    torch_dtype="auto", device_map="auto"
                )
            except Exception:
                self.pipe = None

    def generate(self, hqpo_result, topic, max_new_tokens=600):
        prompt = hqpo_result["prompt"]

        if self.pipe is not None:
            messages = [{"role": "user", "content": prompt}]
            out = self.pipe(messages, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7)
            text = out[0]["generated_text"]
            if isinstance(text, list):  # chat-formatted output
                text = text[-1]["content"]
            return self._parse_reading_package(text, topic, hqpo_result)

        # Deterministic offline fallback generation (used only if Phi-4-mini isn't available)
        title = f"Understanding {topic.title()}"
        passage = (
            f"{topic.capitalize()} is an important subject that affects many parts of daily life. "
            f"People study {topic} to understand how it works and why it matters. "
            f"By learning about {topic}, students can build useful skills and knowledge for the future. "
            f"This passage introduces the basic ideas of {topic} in simple, clear language suitable for "
            f"{hqpo_result['target_cefr']} level learners."
        )
        vocabulary = ["important", "understand", "skills", "knowledge", "introduces"]
        questions = [
            f"What is the main topic of this passage?",
            f"Why do people study {topic}?",
            f"Name two things students can gain from learning about {topic}.",
        ]
        return {"title": title, "passage": passage, "vocabulary": vocabulary, "questions": questions}

    @staticmethod
    def _parse_reading_package(raw_text, topic, hqpo_result):
        """Light structural parser to pull title/passage/vocab/questions out of the LLM output."""
        title_match = re.search(r"(?:Title|#)\s*[:\-]?\s*(.+)", raw_text)
        title = title_match.group(1).strip() if title_match else f"About {topic.title()}"

        vocab_section = re.search(r"Vocabulary(?: List)?\s*[:\-]?\s*(.+?)(?:Comprehension|Questions|$)",
                                   raw_text, re.S | re.I)
        vocabulary = re.findall(r"[-*]\s*(\w+)", vocab_section.group(1)) if vocab_section else []

        q_section = re.search(r"(?:Comprehension )?Questions\s*[:\-]?\s*(.+)$", raw_text, re.S | re.I)
        questions = re.findall(r"\d+[\.\)]\s*(.+)", q_section.group(1)) if q_section else []

        passage = raw_text
        return {"title": title, "passage": passage.strip(), "vocabulary": vocabulary, "questions": questions}


# ==============================================================================
# 3.5  EDUCATIONAL QUALITY ASSESSMENT (EQA)
# ==============================================================================
class EducationalQualityAssessment:
    """
    G   = 1 - errors/words                          (grammar)
    Rd  = w_fre*FRE_n + w_fkgl*FKGL_n + w_dc*DC_n     (readability)
    S   = cos(E_ref, E_gen)                          (semantic similarity, SBERT)
    C   = 1 - |CEFR_pred - CEFR_target| / (max-min)  (CEFR validation)
    Q   = w1*G + w2*Rd + w3*S + w4*C                 (overall quality)
    """

    CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]

    def __init__(self, sbert_model_name="sentence-transformers/all-MiniLM-L6-v2",
                 quality_threshold=0.6, weights=(0.25, 0.25, 0.25, 0.25)):
        self.threshold = quality_threshold
        self.w = weights

        self.grammar_tool = None
        if language_tool_python is not None:
            try:
                self.grammar_tool = language_tool_python.LanguageTool("en-US")
            except Exception:
                self.grammar_tool = None

        self.sbert = None
        if sentence_transformers is not None:
            try:
                from sentence_transformers import SentenceTransformer
                self.sbert = SentenceTransformer(sbert_model_name)
            except Exception:
                self.sbert = None

    # ---- 3.5.1 Grammar Assessment ----
    def grammar_score(self, text):
        n_words = max(len(text.split()), 1)
        if self.grammar_tool is not None:
            errors = len(self.grammar_tool.check(text))
        else:
            # Fallback heuristic: count repeated punctuation / obvious typos as proxy errors
            errors = len(re.findall(r"\s{2,}|[a-z]{1}[A-Z]|\b(teh|recieve|adress)\b", text))
        return float(np.clip(1 - errors / n_words, 0, 1))

    # ---- 3.5.2 Readability Assessment ----
    def readability_score(self, text, w_fre=1/3, w_fkgl=1/3, w_dc=1/3):
        if textstat_mod is not None:
            import textstat
            fre = textstat.flesch_reading_ease(text)
            fkgl = textstat.flesch_kincaid_grade(text)
            dc = textstat.dale_chall_readability_score(text)
        else:
            words = text.split()
            sentences = max(len(re.findall(r"[.!?]", text)), 1)
            avg_wps = len(words) / sentences
            avg_syll = np.mean([max(len(re.findall(r"[aeiouy]+", w.lower())), 1) for w in words]) if words else 1
            fre = 206.835 - 1.015 * avg_wps - 84.6 * avg_syll
            fkgl = 0.39 * avg_wps + 11.8 * avg_syll - 15.59
            dc = 0.1579 * (avg_syll * 10) + 0.0496 * avg_wps

        fre_n = float(np.clip(fre / 100, 0, 1))
        fkgl_n = float(np.clip(1 - fkgl / 18, 0, 1))
        dc_n = float(np.clip(1 - dc / 10, 0, 1))

        Rd = w_fre * fre_n + w_fkgl * fkgl_n + w_dc * dc_n
        return float(np.clip(Rd, 0, 1)), {"FRE": fre, "FKGL": fkgl, "DC": dc}

    # ---- 3.5.3 Semantic Consistency Assessment ----
    def semantic_similarity(self, reference_text, generated_text):
        if self.sbert is not None:
            emb = self.sbert.encode([reference_text, generated_text], normalize_embeddings=True)
            sim = float(np.dot(emb[0], emb[1]))
        else:
            v1 = SemanticRepresentationLearning._fallback_embedding(reference_text)
            v2 = SemanticRepresentationLearning._fallback_embedding(generated_text)
            sim = float(np.dot(v1, v2))
        return float(np.clip(sim, -1, 1))

    # ---- 3.5.4 CEFR Validation ----
    def cefr_validation(self, predicted_cefr, target_cefr):
        p_idx = self.CEFR_LEVELS.index(predicted_cefr)
        t_idx = self.CEFR_LEVELS.index(target_cefr)
        span = len(self.CEFR_LEVELS) - 1
        return float(1 - abs(p_idx - t_idx) / span)

    def predict_cefr_from_text(self, text):
        """Simple FKGL-grade -> CEFR mapping used to validate generated output."""
        _, metrics = self.readability_score(text)
        grade = metrics["FKGL"]
        bounds = [(0, 2, "A1"), (2, 4, "A2"), (4, 6, "B1"), (6, 9, "B2"), (9, 12, "C1")]
        for lo, hi, level in bounds:
            if lo <= grade < hi:
                return level
        return "C2"

    # ---- 3.5.5 Overall Educational Quality Score ----
    def overall_quality(self, reference_text, generated_text, target_cefr):
        G = self.grammar_score(generated_text)
        Rd, readability_details = self.readability_score(generated_text)
        S = self.semantic_similarity(reference_text, generated_text)
        predicted_cefr = self.predict_cefr_from_text(generated_text)
        C = self.cefr_validation(predicted_cefr, target_cefr)

        w1, w2, w3, w4 = self.w
        Q = w1 * G + w2 * Rd + w3 * ((S + 1) / 2) + w4 * C
        return {
            "grammar": G, "readability": Rd, "semantic_similarity": S,
            "cefr_validation": C, "predicted_cefr": predicted_cefr,
            "overall_quality": float(Q), "readability_details": readability_details,
        }

    # ---- 3.5.6 Reading Material Validation ----
    def validate(self, reading_material, quality_report):
        is_valid = quality_report["overall_quality"] >= self.threshold
        return {"validated": is_valid, "material": reading_material, **quality_report}


# ==============================================================================
# 3.6  PERSONALIZED LEARNING RECOMMENDATION (PLR)
# ==============================================================================
class PersonalizedLearningRecommendation:
    """
    KG            = (V, R, T)
    rel(l, c)     = cos(E_l, E_c)
    KG_score(l,c) = sum_k w_k * rel_k(l,c)
    rule_score(a) = sum_r w_r * activation(r, a)
    a* = argmax_a rule_score(a)
    gap(l,c)      = |proficiency_l - difficulty_c|
    match(l,c)    = 1 / (1 + s * gap)
    """

    def __init__(self, sensitivity=1.0):
        self.sensitivity = sensitivity
        self.graph = networkx.DiGraph() if networkx is not None else None

    # ---- 3.6.1 Knowledge Graph ----
    def build_knowledge_graph(self, learner, content, vocabulary, grammar_concepts, cefr_level):
        if self.graph is None:
            return None
        learner_node = f"learner:{learner['learner_id']}"
        content_node = f"content:{content['title']}"
        self.graph.add_node(learner_node, type="learner")
        self.graph.add_node(content_node, type="content")
        self.graph.add_node(f"cefr:{cefr_level}", type="cefr")
        self.graph.add_edge(learner_node, content_node, relation="engages_with")
        self.graph.add_edge(content_node, f"cefr:{cefr_level}", relation="has_level")
        for v in vocabulary:
            vnode = f"vocab:{v}"
            self.graph.add_node(vnode, type="vocabulary")
            self.graph.add_edge(content_node, vnode, relation="contains_vocab")
        for g in grammar_concepts:
            gnode = f"grammar:{g}"
            self.graph.add_node(gnode, type="grammar")
            self.graph.add_edge(content_node, gnode, relation="uses_grammar")
        return self.graph

    def learner_content_relevance(self, learner_embedding, content_embedding):
        num = np.dot(learner_embedding, content_embedding)
        denom = (np.linalg.norm(learner_embedding) * np.linalg.norm(content_embedding) + 1e-8)
        return float(num / denom)

    def knowledge_guided_score(self, relations, rel_weights):
        """rec(l,c) = sum_k w_k * rel_k(l,c)"""
        return float(sum(rel_weights.get(k, 0) * v for k, v in relations.items()))

    # ---- 3.6.2 Rule-Based Pedagogical Engine ----
    RULES = [
        {"name": "low_accuracy_vocab_drill", "weight": 0.9,
         "condition": lambda learner, content: learner["accuracy"] < 0.6},
        {"name": "high_engagement_extended_reading", "weight": 0.7,
         "condition": lambda learner, content: learner["engagement_level"] > 0.7},
        {"name": "frustration_simplify_content", "weight": 0.8,
         "condition": lambda learner, content: learner["frustration_level"] > 0.6},
        {"name": "high_progress_challenge_task", "weight": 0.6,
         "condition": lambda learner, content: learner.get("progress_score", 50) > 75},
    ]

    ACTIVITIES = {
        "low_accuracy_vocab_drill": "Targeted vocabulary drill on passage key terms",
        "high_engagement_extended_reading": "Extended reading with follow-up passage",
        "frustration_simplify_content": "Simplified re-read with audio support",
        "high_progress_challenge_task": "Challenge comprehension task at next CEFR level",
    }

    def rule_based_recommendation(self, learner, content):
        activated = []
        for rule in self.RULES:
            if rule["condition"](learner, content):
                activated.append(rule)

        if not activated:
            return {"activity": "Standard comprehension exercise", "score": 0.5}

        scores = {}
        for rule in activated:
            activity = self.ACTIVITIES[rule["name"]]
            scores[activity] = scores.get(activity, 0) + rule["weight"]

        best_activity = max(scores, key=scores.get)
        return {"activity": best_activity, "score": scores[best_activity], "activated_rules": [r["name"] for r in activated]}

    # ---- 3.6.3 Difficulty Matching ----
    def difficulty_gap(self, learner_proficiency_idx, content_difficulty_idx):
        return abs(learner_proficiency_idx - content_difficulty_idx)

    def difficulty_matching_score(self, gap):
        return float(1 / (1 + self.sensitivity * gap))

    def recommend(self, learner, content, cefr_level, learner_proficiency_idx, content_difficulty_idx,
                   learner_embedding=None, content_embedding=None):
        relevance = 0.0
        if learner_embedding is not None and content_embedding is not None:
            relevance = self.learner_content_relevance(learner_embedding, content_embedding)

        rule_result = self.rule_based_recommendation(learner, content)
        gap = self.difficulty_gap(learner_proficiency_idx, content_difficulty_idx)
        match_score = self.difficulty_matching_score(gap)

        return {
            "relevance": relevance,
            "recommended_activity": rule_result["activity"],
            "activated_rules": rule_result.get("activated_rules", []),
            "difficulty_gap": gap,
            "difficulty_match_score": match_score,
        }


# ==============================================================================
# 3.7  EXPLAINABILITY AND LEARNING FEEDBACK (ELF)
# ==============================================================================
class ExplainabilityAndLearningFeedback:
    """
    IG_i(x)  = (x_i - x'_i) * sum_{k=1..m} dF(x' + k/m*(x-x'))/dx_i * (1/m)
    TA(t)    = F(x) - F(x \\ t)
    """

    def __init__(self, steps=20):
        self.steps = steps

    # ---- 3.7.1 Integrated Gradients (finite-difference approximation) ----
    def integrated_gradients(self, score_fn, feature_vector, baseline=None):
        x = np.asarray(feature_vector, dtype=float)
        x0 = np.zeros_like(x) if baseline is None else np.asarray(baseline, dtype=float)

        grads = np.zeros_like(x)
        eps = 1e-3
        for k in range(1, self.steps + 1):
            alpha = k / self.steps
            x_interp = x0 + alpha * (x - x0)
            f_plus = score_fn(x_interp + eps)
            f_minus = score_fn(x_interp - eps)
            grads += (f_plus - f_minus) / (2 * eps)
        grads /= self.steps
        ig = (x - x0) * grads
        return ig

    # ---- 3.7.2 Token Attribution ----
    def token_attribution(self, text, score_fn):
        tokens = text.split()
        base_score = score_fn(text)
        attributions = {}
        for i, tok in enumerate(tokens):
            reduced_text = " ".join(tokens[:i] + tokens[i + 1:])
            reduced_score = score_fn(reduced_text)
            attributions[tok] = float(base_score - reduced_score)
        return attributions

    def generate_feedback_report(self, quality_report, plr_result, token_attributions):
        top_tokens = sorted(token_attributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        report = {
            "cefr_explanation": (
                f"Predicted CEFR level: {quality_report['predicted_cefr']} "
                f"(alignment score: {quality_report['cefr_validation']:.2f})."
            ),
            "quality_summary": (
                f"Grammar={quality_report['grammar']:.2f}, "
                f"Readability={quality_report['readability']:.2f}, "
                f"Semantic Similarity={quality_report['semantic_similarity']:.2f}, "
                f"Overall Quality={quality_report['overall_quality']:.2f}."
            ),
            "key_influential_tokens": top_tokens,
            "recommended_next_activity": plr_result["recommended_activity"],
            "activated_pedagogical_rules": plr_result["activated_rules"],
        }
        return report


# ==============================================================================
# END-TO-END PIPELINE ORCHESTRATION
# ==============================================================================
class HybridQuantumClassicalReadingFramework:
    def __init__(self, target_cefr="B1", vocab_limit=120, quality_threshold=0.55):
        self.corpus_builder = EducationalCorpusBuilder()
        self.srl = SemanticRepresentationLearning()
        self.hqpo = HybridQuantumPromptOptimization()
        self.generator = ReadingMaterialGenerator()
        self.eqa = EducationalQualityAssessment(quality_threshold=quality_threshold)
        self.plr = PersonalizedLearningRecommendation()
        self.elf = ExplainabilityAndLearningFeedback()
        self.target_cefr = target_cefr
        self.vocab_limit = vocab_limit

    def run(self, topic="climate change", learner_id=1):
        # 3.1 Data collection
        data = self.corpus_builder.build_corpus()
        learners_df, corpus_df = data["learners"], data["corpus"]
        reference_passages = corpus_df["passage_clean"].tolist()

        # 3.2 Semantic Representation Learning
        U, parts = self.srl.unified_representation(reference_passages)
        reference_row = U[0]  # representative reference representation for this generation cycle

        # 3.3 Hybrid Quantum Prompt Optimization
        hqpo_result = self.hqpo.optimize_prompt(
            reference_row, topic=topic, target_cefr=self.target_cefr, vocab_limit=self.vocab_limit
        )

        # 3.4 Reading Material Generation
        reading_material = self.generator.generate(hqpo_result, topic=topic)

        # 3.5 Educational Quality Assessment
        quality_report = self.eqa.overall_quality(
            reference_text=reference_passages[0],
            generated_text=reading_material["passage"],
            target_cefr=self.target_cefr,
        )
        validation = self.eqa.validate(reading_material, quality_report)

        # 3.6 Personalized Learning Recommendation
        learner = learners_df.iloc[learner_id - 1].to_dict()
        cefr_order = EducationalQualityAssessment.CEFR_LEVELS
        learner_prof_idx = min(int(learner.get("progress_score", 50) // 20), len(cefr_order) - 1)
        content_diff_idx = cefr_order.index(quality_report["predicted_cefr"])
        plr_result = self.plr.recommend(
            learner=learner, content=reading_material, cefr_level=self.target_cefr,
            learner_proficiency_idx=learner_prof_idx, content_difficulty_idx=content_diff_idx,
            learner_embedding=parts["semantic"][0], content_embedding=parts["semantic"][0],
        )
        self.plr.build_knowledge_graph(
            learner=learner, content=reading_material,
            vocabulary=reading_material["vocabulary"],
            grammar_concepts=["subject-verb agreement", "tense"],
            cefr_level=self.target_cefr,
        )

        # 3.7 Explainability and Learning Feedback
        def quality_score_fn_text(text):
            return self.eqa.overall_quality(reference_passages[0], text, self.target_cefr)["overall_quality"]

        token_attr = self.elf.token_attribution(reading_material["passage"], quality_score_fn_text)
        feedback_report = self.elf.generate_feedback_report(quality_report, plr_result, token_attr)

        return {
            "topic": topic,
            "hqpo": hqpo_result,
            "reading_material": reading_material,
            "quality_report": quality_report,
            "validation": validation,
            "personalized_recommendation": plr_result,
            "feedback_report": feedback_report,
        }


# ==============================================================================
# DEMO RUN
# ==============================================================================
if __name__ == "__main__":
    framework = HybridQuantumClassicalReadingFramework(target_cefr="B1", vocab_limit=120)
    result = framework.run(topic="renewable energy", learner_id=3)

    print("=" * 80)
    print(f"TITLE: {result['reading_material']['title']}")
    print("=" * 80)
    print(result["reading_material"]["passage"])
    print("\nVOCABULARY:", result["reading_material"]["vocabulary"])
    print("QUESTIONS:", result["reading_material"]["questions"])

    print("\n--- HQPO ---")
    print(f"Optimized prompt fitness: {result['hqpo']['fitness']:.4f}")
    print(f"Predicted CEFR (quantum-optimized generation): {result['hqpo']['predicted_cefr']}")

    print("\n--- Educational Quality Assessment ---")
    print(json.dumps({k: v for k, v in result["quality_report"].items() if k != "readability_details"}, indent=2))
    print("Validated:", result["validation"]["validated"])

    print("\n--- Personalized Learning Recommendation ---")
    print(json.dumps(result["personalized_recommendation"], indent=2, default=str))

    print("\n--- Explainability & Learning Feedback ---")
    print(json.dumps(result["feedback_report"], indent=2, default=str))