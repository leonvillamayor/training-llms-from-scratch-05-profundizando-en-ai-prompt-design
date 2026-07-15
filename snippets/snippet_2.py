"""
Episodio 5 · Few-shot prompting: enseñar con ejemplos, no con explicaciones.

Ilustra la transición zero-shot -> one-shot -> few-shot sobre clasificación
de sentimiento, usando la API de OpenAI (>=1.0).

Requisitos:
    pip install openai>=1.0
    export OPENAI_API_KEY="sk-..."   # nunca hardcodear en el articulo
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Final

from openai import OpenAI, APIError, RateLimitError


# ---------- Configuracion tipada ----------

@dataclass(frozen=True)
class PromptExample:
    """Un par (input, output) que el modelo ve ANTES de la peticion real."""
    text: str
    label: str


# Catalogo de ejemplos didacticos (3 clases, balanceado).
DEMO_EXAMPLES: Final[tuple[PromptExample, ...]] = (
    PromptExample("El servicio fue rapido y amable",          "positivo"),
    PromptExample("La comida estaba fria y salada",           "negativo"),
    PromptExample("Recibí el paquete en la fecha indicada",   "neutro"),
)

SYSTEM_INSTRUCTIONS: Final[str] = (
    "Clasifica el sentimiento de la frase del usuario. "
    "Responde UNICAMENTE con una de estas tres palabras: "
    "positivo, negativo o neutro. Sin puntos, sin explicaciones."
)


# ---------- Construccion del prompt ----------

def build_messages(
    examples: tuple[PromptExample, ...],
    target_text: str,
) -> list[dict[str, str]]:
    """
    Few-shot a estilo 'conversation': los pares (input, output) viven en
    turnos alternos user/assistant. El TARGET va al FINAL como user
    para que el modelo continue el patron.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
    ]
    for ex in examples:
        messages.append({"role": "user",      "content": ex.text})
        messages.append({"role": "assistant", "content": ex.label})
    messages.append({"role": "user", "content": target_text})
    return messages


# ---------- Llamada al modelo ----------

def classify(
    client: OpenAI,
    model: str,
    examples: tuple[PromptExample, ...],
    text: str,
) -> str:
    """Devuelve SOLO la etiqueta (limpieza minima)."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_messages(examples, text),
            temperature=0.0,           # comparabilidad entre variantes
            max_tokens=4,              # basta para una palabra
        )
    except RateLimitError as exc:
        sys.exit(f"[rate-limit] espera y reintenta: {exc}")
    except APIError as exc:
        sys.exit(f"[api-error] {exc.__class__.__name__}: {exc}")

    raw: str = (response.choices[0].message.content or "").strip().lower()
    # El modelo a veces anade "Positivo." -> nos quedamos con la primera palabra.
    label = raw.split()[0].rstrip(".,;:!?") if raw else "neutro"
    return label if label in {"positivo", "negativo", "neutro"} else "neutro"


# ---------- Demo comparativa ----------

def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("Falta OPENAI_API_KEY en el entorno.")

    client: OpenAI = OpenAI()  # recoge la key de os.environ
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    target: str = "La bateria dura apenas dos horas, una decepcion"
    expected: str = "negativo"

    scenarios: dict[str, tuple[PromptExample, ...]] = {
        "zero-shot":  (),
        "one-shot":   DEMO_EXAMPLES[:1],
        "few-shot 3": DEMO_EXAMPLES,
    }

    print(f"Frase:  {target}\nEsperado: {expected}\n")
    for name, ex in scenarios.items():
        pred = classify(client, model, ex, target)
        mark = "OK " if pred == expected else "FAIL"
        print(f"  {name:<11} -> {pred:<8}  [{mark}]")


if __name__ == "__main__":
    main()