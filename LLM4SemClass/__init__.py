from __vars__ import *
from __functions__ import *

# Prüft, ob die API-Schlüssel für den Produktivbetrieb vorhanden sind
keyfile = os.path.join(project_dir, "__keysprod__.py")
if os.path.isfile(keyfile):
    from __keysprod__ import *
else:
    print("Bitte legen Sie die Datei '__keysprod__.py an (nach dem Muster von '__keysdev__.py'")
    exit(2)

