from datetime import datetime

# Aktuelles Datum und Uhrzeit
datum = datetime.now().strftime("%Y%m%d%H%M")

# Prompt für die Generierung von Beispielsätzen zu einer Bedeutung
prompt_sentences = 'Generiere mir 10 Beispielsätze, in denen die Bedeutung "%s" enthalten ist. Nummeriere die Beispielsätze, aber füge ihnen jeweils nichts weiter an!'

# Prompt für die Zuordnung von Sachgruppen zu Beispielsätzen
prompt_mapping = '''Analysiere die untenstehenden 10 Beispielsätze hinsichtlich der Bedeutung von "%s", indem du maximal drei passende Einträge aus der untenstehenden Kategorienliste zuordnest.
Treffe deine Auswahl ausschließlich anhand der bereitgestellten Beispielsätze und der gegebenen Kategorien.
Verwende keine weiteren Beispiele oder Ergänzungen, die nicht direkt aus den 10 Sätzen stammen.
Gib als Antwort ausschließlich die Nummern der passenden Einträge aus, keine weiteren Erklärungen oder ähnliches!

**Hier sind die 10 Beispielsätze:**

%s


**Hier ist die Kategorienliste:**

%s

'''

# Mapping für Kurzschreibweisen der Modelle
model_mapping = {
    # siehe https://docs.mistral.ai/getting-started/models/models_overview/#api-versioning
    "mistral": "mistral-medium-latest",
    "mistral-medium": "mistral-medium-latest",
    "mistral-large": "mistral-large-latest",
    # siehe https://ai.google.dev/gemini-api/docs/models?hl=de
    "gemini": "gemini-2.5-flash",
    "gemini-flash": "gemini-2.5-flash",
    "gemini-pro": "gemini-2.5-pro",
    # siehe https://platform.openai.com/docs/pricing
    "gpt": "gpt-4.1",
    "4o": "gpt-4o",
    # siehe https://docs.anthropic.com/en/docs/build-with-claude/batch-processing#supported-models
    "claude": "claude-sonnet-4-20250514",
    "claude-4": "claude-sonnet-4-20250514",
    "sonnet": "claude-sonnet-4-20250514",
    "claude-sonnet": "claude-sonnet-4-20250514",
    "opus": "claude-opus-4-20250514",
    "claude-opus": "claude-opus-4-20250514",
    "claude-3.7": "claude-3-7-sonnet-20250219",
    "claude-3.5": "claude-3-5-sonnet-20240620",
    "haiku": "claude-3-5-haiku-20241022",
}
model_mapping_keys = model_mapping.keys()

# Sortierschlüssel der einzelnen Modelle
sorting_keys = {
    "anthropic": "custom_id",
    "google": "key",
    "mistralai": "custom_id",
    "openai": "custom_id",
}