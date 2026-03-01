from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()


# ---------- Modele ----------

class FeatureComparison(BaseModel):
    feature: str = Field(description="Aspectul analizat")
    rationale: str = Field(
        description="Rationamentul complet pentru acest aspect, scris inainte de a decide castigatorul"
    )
    winner: str = Field(description="Varianta mai buna pentru acest aspect")


class Verdict(BaseModel):
    comparisons: list[FeatureComparison]
    rationale: str = Field(
        description="Analiza globala scrisa inainte de verdictul final, luand in calcul toate aspectele"
    )
    winner: str = Field(description="Raspunsul final corect")
    explanation: str = Field(description="Explicatie scurta pentru utilizator")


# ---------- Logica ----------

def evaluate_question(question: str, option_a: str, option_b: str) -> Verdict:
    prompt = f"""
    Ti se da urmatoarea intrebare cu doua variante posibile de raspuns.
    Analizeaza fiecare aspect relevant si explica-ti logica pas cu pas 
    INAINTE de a decide care varianta este corecta.

    Intrebare: {question}
    Varianta A: {option_a}
    Varianta B: {option_b}
    """

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format=Verdict,
    )

    return response.choices[0].message.parsed


def print_result(result: Verdict):
    print("\n" + "=" * 60)
    print("ANALIZA PE ASPECTE:")
    for c in result.comparisons:
        print(f"\n  Aspect: {c.feature}")
        print(f"  Rationament: {c.rationale}")
        print(f"  Mai bun: {c.winner}")
    print("\nRAZONAMENT GLOBAL:")
    print(f"  {result.rationale}")
    print(f"\nRASPUNS FINAL: {result.winner}")
    print(f"EXPLICATIE: {result.explanation}")
    print("=" * 60)


# ---------- Main ----------

if __name__ == "__main__":
    # Intrebare 1: geografie
    print("\n>>> INTREBAREA 1: Capitala Columbiei")
    r1 = evaluate_question(
        question="Care este capitala Columbiei?",
        option_a="Bogota",
        option_b="Medellin"
    )
    print_result(r1)

    # Intrebare 2: stiinte
    print("\n>>> INTREBAREA 2: Planeta cea mai apropiata de Soare")
    r2 = evaluate_question(
        question="Care planeta din sistemul solar este cea mai apropiata de Soare?",
        option_a="Venus",
        option_b="Mercur"
    )
    print_result(r2)

    # Intrebare 3: istorie
    print("\n>>> INTREBAREA 3: Primul om pe Luna")
    r3 = evaluate_question(
        question="In ce an a pasit primul om pe suprafata Lunii?",
        option_a="1969",
        option_b="1971"
    )
    print_result(r3)
