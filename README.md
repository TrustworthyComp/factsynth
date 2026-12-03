# Exposing the Provenance-as-Falsity Shortcut in Fake News Video Detection via Claim-Preserving T2V Regeneration

This repository contains the official implementation of the AAAI27 paper, **Exposing the Provenance-as-Falsity Shortcut in Fake News Video Detection via Claim-Preserving T2V Regeneration**.


## FactSynth

You can download the FactSynth dataset via: [FactSynth](https://drive.google.com/file/d/16ce4ryYbUrvqcbX18wXZLF0jF_fUc4xE/view?usp=sharing)

**Important Access Statement**
- This release contains only videos generated with HunyuanVideo, Kling 3, and Seedance 2.0.
- It does not contain any original FakeSV and WildFakeBench videos, textual claims, transcripts, social context, or other original FakeSv and WildFakeBench content.
- Users must independently apply to the FakeSV and WildFakeBench authors and obtain authorization before using FactSynth dataset.






## ANCHOR

## 1. Install

Use Python 3.11 or newer. Install `ffmpeg` and `ffprobe` with libx264, libass, and drawtext support, plus a font covering the input language. Set `ANCHOR_FONT_PATH` in `.env` if your font is not detected automatically.

From the repository root:

```bash
cd ANCHOR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

Run all remaining commands from `ANCHOR/`.

## 2. Prepare the input data

Place the preprocessed source data under the directory configured by `DATASETS_ROOT`:

```text
datasets/
  FakeSV/
    data_complete.json
    frames/{vid}/{0..7}.png
    vid_time3_train.txt
    vid_time3_val.txt
    vid_time3_test.txt
  wildefake/
    WildFake.jsonl
    frames/{vid}/{0..7}.png
    vid_time3_train.txt
    vid_time3_val.txt
    vid_time3_test.txt
  ASR_OUT/transcripts/
    FakeSV/{vid}.txt
    wildfake/{vid}.txt
```

Keep the `wildefake` directory spelling shown above. Both metadata files use JSON Lines, including `data_complete.json`. Metadata must contain `video_id` and `annotation`; generation uses records annotated `真`. Each split file contains one video ID per line. Every input video requires eight ordered frames named `0.png` through `7.png`. Source ASR files are optional.

## 3. Configure `.env`

Fill in your LLM endpoint and API key:

```dotenv
GPT_BASE_URL=
GPT_API_KEY=
GPT_MODEL=gpt-5.4
```

Configure Seedance and Kling independently, then select the adapter for the run.

For Seedance:

```dotenv
T2V_PROVIDER=seedance
SEEDANCE_BASE_URL=
SEEDANCE_API_KEY=
SEEDANCE_MODEL=
```

For Kling:

```dotenv
T2V_PROVIDER=kling
KLING_BASE_URL=
KLING_API_KEY=
KLING_MODEL=
```

Fill the blank fields with your own settings. Model IDs must be accepted by the compatible service you choose. `GPT_BASE_URL` accepts an OpenAI-compatible base URL or Chat Completions endpoint. Each video base URL is the complete task-submission endpoint; polling appends the task ID. Endpoints must use HTTPS and contain no embedded credentials, query, or fragment.

Set the input, output, and runtime paths:

```dotenv
DATASETS_ROOT=./datasets
FACTSYNTH_ROOT=./outputs
ANCHOR_RUNTIME_ROOT=./runtime
RUN_NAMESPACE=my_run
```

Relative paths resolve from `ANCHOR/` when following these commands. Use a new `RUN_NAMESPACE` when changing the adapter, endpoint, model, or input configuration.

## 4. Validate the inputs

```bash
python -m anchor.cli --env-file .env validate-data --dataset both
```

Use `--dataset FakeSV` or `--dataset WildFake` to validate one dataset. This command reads the input files without calling generation APIs.

## 5. Run generation

- `T2V_PROVIDER` in `.env` selects Seedance or Kling for the current run.
- `--selection-file` selects which video IDs (`vid`) are processed in that run.

Create `selection.txt` with one video ID per line from the selected dataset's test split. Then run:

```bash
python -m anchor.cli --env-file .env full --dataset FakeSV \
  --selection-file selection.txt --split test --yes-run-full
```

Use `--dataset WildFake` for WildFake inputs. To process all eligible true-news inputs in the test split, omit `--selection-file selection.txt`. Generation calls the LLM and video APIs configured in `.env`.

Accepted outputs are written under `FACTSYNTH_ROOT`:

```text
outputs/
  {dataset}/{vid}.mp4
  watermarked/{dataset}/{vid}.mp4
  work/{namespace}/{dataset}/{vid}/
```

Output dataset names are `FakeSV` and `WildFake`. Check progress with:

```bash
python -m anchor.cli --env-file .env status --dataset both
```

If a run is interrupted, repeat the same generation command with the same configuration and namespace to resume from validated artifacts.


# Acknowledgements

This project builds upon the following research resources.
- FakeSV and WildFakeBench served as the source benchmark for constructing FactSynth and provides the vid identifiers used for data association. FakeSV and WildFakeBench content are not redistributed in this repository; users must independently request access from the authors.


We sincerely thank the authors and maintainers of these projects for making their research and resources available to the community.
