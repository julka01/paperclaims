# PaperClaims

`PaperClaims` is a local CLI for checking whether a paper's claims are actually
supported by the artifact bundle that came with it.

The intended workflow is:

`paper PDF or markdown -> claim extraction -> artifact-bundle evidence -> verification report`

This project is intentionally local-first. It does not depend on web lookups or
external services for the core workflow. The paper provides the claims, and the
submitted artifacts provide the evidence.

## What It Verifies

`PaperClaims` currently verifies claim types that are realistic to check from a
paper's accompanying bundle:

- model and submission entrypoints
- optimizer and training defaults
- architecture features
- validation split and loss behavior
- ensemble structure
- checkpoint and weight artifact presence
- selected values recoverable from configs, JSON outputs, and text artifacts

Verdicts are reported as:

- `supported`
- `contradicted`
- `unclear`
- `unverifiable`

## Repository Layout

- `paperclaims/`: CLI, document readers, verifier logic, tests, and a bundled demo artifact bundle

## Quick Start

Verify a local artifact description:

```bash
python3 -m paperclaims \
  paperclaims/fixtures/smoothsplatnet_bundle/models/smoothsplatnet/training_process.md \
  --artifact-root paperclaims/fixtures/smoothsplatnet_bundle \
  --artifact-scope models/smoothsplatnet
```

Verify a paper PDF against its provided artifacts:

```bash
python3 -m paperclaims \
  paper.pdf \
  --artifact-root /path/to/artifacts \
  --artifact-scope models/smoothsplatnet
```

Emit machine-readable output:

```bash
python3 -m paperclaims \
  paper.pdf \
  --artifact-root /path/to/artifacts \
  --format json
```

## Development

Run tests:

```bash
python3 -m unittest discover -s paperclaims/tests -p 'test_*.py'
```

Optional syntax check:

```bash
PYTHONPYCACHEPREFIX=/tmp/paperclaims_pycache python3 -m compileall paperclaims
```

More detailed workflow, scope, and limitations are documented in
[`paperclaims/README.md`](paperclaims/README.md).
