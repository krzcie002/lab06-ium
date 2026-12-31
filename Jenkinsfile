pipeline {
    agent {
        docker {
            image 'lab08-jenkins-agent:1.0'
        }
    }

    // Pomijamy automatyczny checkout, ponieważ mamy osobny, pierwszy etap Checkout.
    options {
        skipDefaultCheckout(true)
    }

    // Konfiguracja potrzebna do uruchomienia pipeline'u ML
    environment {
        DATA_PATH = 'data/wine.csv'
        TEST_SIZE = '0.2'
        RANDOM_SEED = '42'
        //scieza z prawem zapisu
        UV_CACHE_DIR = '/tmp/uv-cache'
        MODEL_TYPE = 'logistic_regression'
        MODEL_MAX_ITER = '1000'
        MODEL_C = '1.0'
        MODEL_SOLVER = 'lbfgs'

        MODEL_PATH = 'model.pkl'
        RESULTS_PATH = 'results/wyniki.txt'
    }

    stages {

        // Pobranie kodu z repozytorium
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        // Utworzenie środowiska i instalacja zależności
        stage('Build') {
            steps {
                sh '''
                    uv venv --clear .venv
                    uv pip install --python .venv/bin/python -r requirements.txt
                '''
            }
        }

        // Kontrola formatowania i jakości kodu
        stage('Lint') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"

                    uv run --no-project ruff format --check data_prep.py train.py evaluate.py tests
                    uv run --no-project ruff check data_prep.py train.py evaluate.py tests
                '''
            }
        }

        // Uruchomienie testów jednostkowych
        stage('Test') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"

                    # Dodanie katalogu projektu do ścieżki importowania Pythona
                    export PYTHONPATH="$WORKSPACE"

                    # Uruchomienie testów
                    uv run --no-project python -m pytest -v tests/test_data_prep.py
                '''
            }
        }

        // Trenowanie i ewaluacja modelu
        stage('Train') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"

                    mkdir -p results

                    uv run --no-project python train.py
                    uv run --no-project python evaluate.py
                '''
            }
        }
    }

    // Archiwizacja modelu tylko po poprawnym wykonaniu pipeline'u
    post {
        success {
            archiveArtifacts artifacts: 'model.pkl', fingerprint: true
        }
    }
}