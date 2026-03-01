from sentence_transformers import SentenceTransformer
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

# ---------- Structura intrare cache ----------

@dataclass
class CacheRecord:
    question: str
    answer: str
    embedding: np.ndarray
    created_at: datetime = field(default_factory=datetime.now)
    hits: int = 0


# ---------- Cache semantic ----------

class SemanticCache:
    def __init__(self, threshold: float = 0.85):
        print("Se incarca modelul de embeddings...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.threshold = threshold
        self.records: list[CacheRecord] = []
        print("Cache pregatit.\n")

    def _encode(self, text: str) -> np.ndarray:
        return self.encoder.encode(text, normalize_embeddings=True)

    def _similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def lookup(self, question: str) -> str | None:
        """Cauta un raspuns similar in cache. Returneaza None daca nu gaseste."""
        if not self.records:
            return None

        q_emb = self._encode(question)
        best_score = 0.0
        best_record = None

        for rec in self.records:
            score = self._similarity(q_emb, rec.embedding)
            if score > best_score:
                best_score = score
                best_record = rec

        print(f"[Cache] Scor similaritate: {best_score:.4f} (prag: {self.threshold})")

        if best_score >= self.threshold and best_record:
            best_record.hits += 1
            print(f"[Cache] HIT! Intrebare similara gasita: '{best_record.question}'")
            return best_record.answer

        print("[Cache] MISS. Nicio intrare suficient de similara.")
        return None

    def store(self, question: str, answer: str):
        """Salveaza o noua intrare in cache."""
        emb = self._encode(question)
        self.records.append(CacheRecord(question=question, answer=answer, embedding=emb))
        print(f"[Cache] Salvat: '{question[:55]}...' " if len(question) > 55 else f"[Cache] Salvat: '{question}'")

    def check_drift(self, question: str, drift_limit: float = 0.45):
        """
        Detecteaza concept drift: daca noua intrebare este foarte diferita
        de tot ce exista in cache, goleste cache-ul.
        """
        if not self.records:
            return

        q_emb = self._encode(question)
        scores = [self._similarity(q_emb, r.embedding) for r in self.records]
        avg = float(np.mean(scores))

        if avg < drift_limit:
            print(f"[Cache] Concept drift detectat (medie: {avg:.3f} < {drift_limit}). Cache golit.")
            self.records.clear()

    def summary(self):
        print(f"\n[Cache] Total intrari: {len(self.records)}")
        for i, r in enumerate(self.records, 1):
            q_short = r.question if len(r.question) <= 50 else r.question[:50] + "..."
            print(f"  {i}. {q_short} | accesari: {r.hits} | adaugat: {r.created_at:%H:%M:%S}")


# ---------- Main ----------

if __name__ == "__main__":
    cache = SemanticCache(threshold=0.85)

    # Populam cache-ul cu cateva raspunsuri
    cache.store(
        "Care este capitala Columbiei?",
        "Capitala Columbiei este Bogota."
    )
    cache.store(
        "Ce planet este cea mai apropiata de Soare?",
        "Mercur este planeta cea mai apropiata de Soare."
    )
    cache.store(
        "In ce an a ajuns primul om pe Luna?",
        "Primul om a pasit pe Luna in 1969, misiunea Apollo 11."
    )

    print("\n--- Test 1: Intrebare identica ---")
    ans = cache.lookup("Care este capitala Columbiei?")
    print(f"Raspuns: {ans}\n")

    print("--- Test 2: Intrebare reformulata similar ---")
    ans = cache.lookup("Spune-mi capitala tarii Columbia")
    print(f"Raspuns: {ans}\n")

    print("--- Test 3: Intrebare similara ca sens ---")
    ans = cache.lookup("Care planeta orbiteaza cel mai aproape de Soare?")
    print(f"Raspuns: {ans}\n")

    print("--- Test 4: Intrebare complet diferita (MISS asteptat) ---")
    ans = cache.lookup("Cate calorii are o pizza Margherita?")
    print(f"Raspuns: {ans}\n")

    print("--- Test 5: Concept drift ---")
    cache.check_drift("Cum se prepara sarmale traditionale romanesti?")

    cache.summary()
