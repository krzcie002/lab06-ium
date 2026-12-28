# LAB06 - Ciągła integracja aplikacji ML

[![CI - Laboratorium 06](https://github.com/krzcie002/lab06-ium/actions/workflows/ci.yml/badge.svg)](https://github.com/krzcie002/lab06-ium/actions/workflows/ci.yml)

## Opis projektu

Projekt przedstawia pipeline ciągłej integracji dla aplikacji
uczenia maszynowego z wykorzystaniem GitHub Actions i Dockera.

## Funkcjonalności

- Automatyczne uruchamianie workflow po pushu do main
  oraz przy pull requestach.
- Uruchamianie testów jednostkowych pytest.
- Trenowanie modelu klasyfikacyjnego.
- Ewaluacja modelu.
- Przechowywanie zależności w cache.
- Publikowanie wytrenowanego modelu jako artefaktu.
- Wykorzystanie GitHub Secrets

## Technologie

- Python 3.11
- Docker
- GitHub Actions
- scikit-learn
- pandas
- pytest