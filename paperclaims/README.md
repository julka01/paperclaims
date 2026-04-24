# PaperClaims

`PaperClaims` is a local CLI for verifying scientific/research claims from a
paper against the provided local artifact bundle that is supposed to support
them.

It is designed for the scoped workflow:

`paper -> extracted claims -> provided artifact bundle -> verification report`

The tool does not need external web sources for this workflow. The paper
supplies the claims, and the submitted artifact bundle supplies the evidence.

## Core Idea

`PaperClaims` is for artifact-grounded verification, not general-purpose fact
checking. It answers:

- "Does the provided bundle support this claim from the paper?"

It does not try to answer:

- "Is this claim true in the broader literature?"
- "Is this result state of the art?"
- "Would the claim still hold after rerunning the full experiment suite?"

## Workflow

1. Read a paper PDF or markdown training/process file
2. Extract claim-like sentences and bullets
3. Search only the provided artifact bundle
4. Verify claims against code, configs, logs, JSON/text artifacts, and weight files
5. Produce a report with `supported`, `contradicted`, `unclear`, or `unverifiable`

## What Counts As An Artifact Bundle

An artifact bundle can include:

- source code
- training and evaluation scripts
- config files
- markdown notes
- logs
- JSON and text result files
- checkpoints and weight files

In a multi-model bundle, you can optionally restrict verification to one
subtree with `--artifact-scope`.

## CLI Contract

Required inputs:

- `paper`: a `.pdf`, `.md`, `.markdown`, or `.txt` document containing claims
- `--artifact-root`: the local artifact bundle to inspect

Optional inputs:

- `--artifact-scope`: restrict evidence search to a model or subdirectory
- `--format json`: emit structured output
- `--include-unverifiable`: show claims the current verifier set cannot decide

Legacy aliases `--root`, `--scope`, and `--include-unhandled` still work.

## Status Meanings

- `supported`: the bundle contains direct evidence for the claim
- `contradicted`: the bundle contains evidence that conflicts with the claim
- `unclear`: the claim was recognized, but the available evidence is incomplete
- `unverifiable`: no current verifier could decide the claim from the provided bundle

## Current Coverage

The current verifier set focuses on common claim types that are feasible to
check from a submitted artifact package:

- entrypoints and zero-arg submission wrappers
- ensemble size and equal-weight averaging
- optimizer and training default hyperparameters
- validation split strategy
- loss/metric shape
- checkpoint and weight artifact presence
- architecture features such as Fourier encoding, coordinate warps, trilinear
  splatting, U-Net blocks, squeeze-and-excitation, residual MLPs, and
  boundary-aware refinement

## Usage

Verify a markdown artifact description:

```bash
python3 -m paperclaims \
  paperclaims/fixtures/smoothsplatnet_bundle/models/smoothsplatnet/training_process.md \
  --artifact-root paperclaims/fixtures/smoothsplatnet_bundle
```

Verify a paper PDF against a local artifact bundle:

```bash
python3 -m paperclaims \
  paper.pdf \
  --artifact-root /path/to/artifacts
```

Restrict evidence search to one model subtree:

```bash
python3 -m paperclaims \
  paper.pdf \
  --artifact-root /path/to/artifacts \
  --artifact-scope models/smoothsplatnet
```

Emit JSON for downstream tooling:

```bash
python3 -m paperclaims \
  paper.pdf \
  --artifact-root /path/to/artifacts \
  --format json
```

## Bundled Demo Bundle

The repository includes a small fixture artifact bundle at:

`paperclaims/fixtures/smoothsplatnet_bundle`

It contains a paper-style training document plus the matching training script
and model files, so the project can be tested and demoed without depending on a
separate checkout.

## Development

Run the test suite:

```bash
python3 -m unittest discover -s paperclaims/tests -p 'test_*.py'
```

Optional syntax check:

```bash
PYTHONPYCACHEPREFIX=/tmp/paperclaims_pycache python3 -m compileall paperclaims
```

## Current Limitation

The main remaining limitation is PDF claim extraction quality. Real multi-column
papers can still produce noisy or overly long claim chunks, so the verification
pipeline is stronger than the current PDF segmentation layer.

This is intentionally CLI-first and stdlib-only so it can live inside a
research repo and be extended quickly.
