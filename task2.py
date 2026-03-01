from pydantic import BaseModel, Field
from openai import OpenAI
from enum import Enum
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()


# ---------- Modele ----------

class GeneratorOutput(BaseModel):
    thinking: str = Field(
        description="Pasii de gandire detaliati inainte de a formula raspunsul"
    )
    answer: str = Field(description="Raspunsul final la intrebare")
    confidence: float = Field(
        description="Cat de sigur esti de raspuns, valoare intre 0.0 si 1.0",
        ge=0.0,
        le=1.0
    )


class ValidationStatus(str, Enum):
    YES = "da"
    NO = "nu"
    UNCLEAR = "nesigur"


class VerifierOutput(BaseModel):
    status: ValidationStatus = Field(
        description="Este logica valida? Raspunde cu: da / nu / nesigur"
    )
    reason: str = Field(description="De ce accepti sau respingi aceasta logica")
    confidence_analysis: str = Field(
        description="Scorul de incredere declarat de generator este realist si justificat?"
    )


# ---------- Generator ----------

def run_generator(question: str, previous_feedback: str = None) -> GeneratorOutput:
    sys_msg = "Esti un asistent care gandeste pas cu pas inainte de a raspunde. Fii sincer cu scorul de incredere."

    user_msg = f"Intrebare: {question}"
    if previous_feedback:
        user_msg += (
            f"\n\nAtentie: raspunsul tau anterior a fost considerat invalid."
            f"\nMotiv: {previous_feedback}"
            f"\nIncearca din nou cu o logica mai clara si mai corecta."
        )

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        response_format=GeneratorOutput,
    )
    return response.choices[0].message.parsed


# ---------- Verificator ----------

def run_verifier(question: str, gen: GeneratorOutput) -> VerifierOutput:
    prompt = (
        f"Intrebare originala: {question}\n\n"
        f"Gandirea generatorului: {gen.thinking}\n"
        f"Raspunsul oferit: {gen.answer}\n"
        f"Scor de incredere declarat: {gen.confidence}\n\n"
        f"Evalueaza daca logica este corecta si daca scorul de incredere este justificat."
    )

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format=VerifierOutput,
    )
    return response.choices[0].message.parsed


# ---------- Pipeline ----------

def solve(question: str, max_tries: int = 3):
    print(f"\n{'=' * 60}")
    print(f"INTREBARE: {question}")
    print(f"{'=' * 60}")

    feedback = None

    for attempt in range(1, max_tries + 1):
        print(f"\n-- Incercarea {attempt} din {max_tries} --")

        gen = run_generator(question, feedback)
        print(f"[Generator] Gandire: {gen.thinking}")
        print(f"[Generator] Raspuns: {gen.answer}")
        print(f"[Generator] Incredere: {gen.confidence:.0%}")

        ver = run_verifier(question, gen)
        print(f"[Verificator] Status: {ver.status.value}")
        print(f"[Verificator] Motiv: {ver.reason}")
        print(f"[Verificator] Analiza incredere: {ver.confidence_analysis}")

        if ver.status == ValidationStatus.YES:
            print(f"\nRASPUNS APROBAT la incercarea {attempt}.")
            return gen, ver

        feedback = ver.reason
        if attempt < max_tries:
            print("Raspuns respins. Se reincearca cu feedback...")

    print(f"\nNu s-a obtinut un raspuns validat dupa {max_tries} incercari.")
    return gen, ver


# ---------- Main ----------

if __name__ == "__main__":
    # Intrebare 1: geografie simpla
    solve("Care este capitala Australiei: Sydney sau Canberra?")

    # Intrebare 2: stiinte
    solve(
        "Ce element chimic are simbolul Au: Argint sau Aur?"
    )

    # Intrebare 3: mai complexa, cu rationament necesar
    solve(
        "Daca un tren pleaca din Madrid la ora 08:00 si ajunge la Barcelona "
        "dupa 2 ore si jumatate, la ce ora soseste?"
    )
