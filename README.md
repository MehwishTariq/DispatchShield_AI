# DispatchShield AI

DispatchShield is a fire-incident triage and briefing prototype. It combines
audio, image, and text analysis to produce a structured incident report with
extracted details, a priority tier, and an indication of whether human
dispatcher review is required.

The project includes a Streamlit web interface, a command-line interface, and a
pipeline benchmark. Model predictions are decision-support outputs and should
not replace dispatcher judgment or established emergency procedures.

## What it does

- Transcribes incident audio and estimates caller distress.
- Analyzes incident images for fire severity.
- Extracts incident details from transcript or supplied text, such as location,
  incident type, setting, injuries, and people trapped.
- Combines available signals into a priority tier and generates a JSON
  briefing.

You can provide audio, an image, text, or a combination of inputs through the
command-line interface. The web interface accepts audio and image uploads.

## Requirements

- Python 3.11 is recommended.
- Install the packages listed in [`requirements.txt`](requirements.txt).
- The audio, NLP, and image models use PyTorch and Hugging Face Transformers.
  The project includes local model files for some classifiers. Hugging Face
  models that are not already cached may be downloaded the first time they are
  needed, so network access may be required on first use.

## Installation

From the repository root, create and activate a virtual environment, then
install the project dependencies.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the web app

From the repository root, run:

```powershell
python -m streamlit run dispatchshield\streamlit_app.py
```

Open the local URL printed by Streamlit. Upload audio, an image, or both, then
select **Generate report**. Supported uploads are WAV, MP3, M4A, FLAC, or OGG
audio and PNG, JPG, JPEG, or WEBP images. The app displays a triage card and
the raw JSON report.

## Run from the command line

The CLI prints a JSON report to standard output and reports processing time to
standard error. Run it as a Python module:

```powershell
python -m dispatchshield.application --audio testdata\audioTest1.mp3 --image testdata\fireTest.jpeg
```

You can also provide just one input:

```powershell
python -m dispatchshield.application --image testdata\fireTest.jpeg
python -m dispatchshield.application --audio testdata\audioTest1.mp3
python -m dispatchshield.application --text "Smoke is coming from a house near Oak Street. Two people may be trapped."
```

If you run the CLI without any input options, it prompts for audio, image, and
text, allowing you to leave any input blank. To show those prompts even when
you have supplied options, use `--interactive`:

```powershell
python -m dispatchshield.application
python -m dispatchshield.application --interactive --audio testdata\audioTest1.mp3
```

The application can also be run directly as a script:

```powershell
python dispatchshield\application.py --text "Smoke is coming from a house near Oak Street."
```

Run `python -m dispatchshield.application --help` to see the CLI options.

## Benchmark the pipeline

The benchmark warms the pipeline, runs repeated measurements, and prints JSON
latency metrics. Provide at least one of `--audio`, `--image`, or `--text`.
`--runs` and `--warmup` must both be at least 1.

```powershell
python -m dispatchshield.scripts.benchmark_pipeline --audio testdata\audioTest1.mp3 --runs 10 --warmup 1
```

For example, benchmark image-only or text-only inputs:

```powershell
python -m dispatchshield.scripts.benchmark_pipeline --image testdata\fireTest.jpeg
python -m dispatchshield.scripts.benchmark_pipeline --text "Smoke reported near Oak Street."
```

## Run the tests

Run the complete test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

## Project layout

```text
dispatchshield/
  application.py       CLI entry point and pipeline setup
  streamlit_app.py     Streamlit web interface
  domain/              Incident and report data types
  engine/              Feature extraction, prioritization, and guardrails
  models/              Audio, NLP, and vision model integrations
  pipeline/            Incident processing pipeline
  reporting/           Report generation and JSON schema
  scripts/             Pipeline benchmark
tests/                 Unit and pipeline tests
testdata/              Sample audio and image inputs
requirements.txt       Python dependencies
```
