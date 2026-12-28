# Obraz bazowy z Pythonem
FROM python:3.11-slim

# Katalog roboczy wewnątrz kontenera
WORKDIR /app

# Najpierw kopiujemy zależności
COPY requirements.txt .

# Instalujemy biblioteki
RUN pip install --no-cache-dir -r requirements.txt

# Kopiujemy pliki projektu i przykładową konfigurację
COPY . .

# Domyślne polecenie uruchamiające trening
CMD ["python", "train.py"]