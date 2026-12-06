import sys
from pathlib import Path

# Permite importar los módulos del repositorio desde la carpeta tests/.
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
