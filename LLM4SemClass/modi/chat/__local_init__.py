import os
import sys

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_langchain_wrapper(options: dict):
    """
    Gibt den passenden LangChain-Wrapper für das angegebene Modell zurück.
    :param options: Optionen für die Generierung, einschließlich des Modells.
    :return: LangChain-Wrapper für das angegebene Modell.
    """

    model = options["model"]
    if "gpt" in model or "o1" in model or "o3" in model or "o4" in model:
        from langchain_openai import ChatOpenAI

        os.environ["OPENAI_API_KEY"] = api_key_openai
        return ChatOpenAI(**options)
    elif "claude" in model:
        from langchain_anthropic import ChatAnthropic

        os.environ["ANTHROPIC_API_KEY"] = api_key_anthropic
        return ChatAnthropic(**options)
    elif "stral" in model or "xtral" in model:
        from langchain_mistralai import ChatMistralAI

        os.environ["MISTRAL_API_KEY"] = api_key_mistralai
        return ChatMistralAI(**options)
    elif "gemini" in model or "gemma" in model:
        from langchain_google_genai import GoogleGenerativeAI
        os.environ["GOOGLE_API_KEY"] = api_key_google

        return GoogleGenerativeAI(**options)
    else:
        print("Bitte wählen Sie einen unterstützten Anbieter über das Modell aus.")
        return None


def get_response(response) -> str:
    """
    Verarbeitet das Response-Objekt der Langchain-Abfrage und wirft einen Fehler,
    falls es leer sein sollte.
    :param response: Response-Objekt
    :return: Antwort der Abfrage
    """

    if not response:
        raise Exception("Fehler: Die API lieferte eine leere Antwort.")
    else:
        try:
            response = response.content
        except:
            pass
    return response
