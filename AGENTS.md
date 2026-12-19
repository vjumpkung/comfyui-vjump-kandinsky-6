# Repository Guidelines

## Project Structure

This repository is a ComfyUI V3 extension. `__init__.py` registers nodes through `get_node_list()` and enables ImageSR Flash detection in `on_load()`.

- Start in `nodes_k6.py` for generation nodes and `loaders.py` for model, text encoder, and audio VAE loaders.
- Use `detection.py` for checkpoint recognition, `model.py` for the transformer, and `piflow.py` for distilled sampling. Keep shared defaults in `core_contract.py` free of runtime imports.
- Audio support lives in `audio_vae.py` and `vae44k/`. Super-resolution code lives in `image_sr.py` and `video_sr/`.
- Find regression tests in `tests/` and importable workflow JSON files in `example_workflows/`.

## Local Development

Place the checkout directly under `ComfyUI/custom_nodes/` and use ComfyUI's Python environment. No separate build is required.

- From the ComfyUI root, run `python main.py` to start the server. Restart after Python changes and search for `VJUMPKUNG` in the node menu.
- From this repository root, run `python -m unittest discover -s tests` to run the suite. Add `-p "test_video_sr.py"` to isolate VideoSR tests.

Keep weights in the ComfyUI model folders listed in `README.md`. Select local checkpoints when opening example workflows.

## Coding Style and Compatibility

Use four-space indentation, module-level imports, `snake_case` functions, `PascalCase` classes, and `UPPER_CASE` constants. Match nearby formatting. The extension has no dedicated formatter or lint configuration.

Use V3 schemas for new nodes and prefix custom node IDs with `VJumpKungKandinsky6`. Preserve existing IDs, input names, and output order so saved workflows still load.

## Testing Guidelines

Add `unittest.TestCase` methods named `test_*` in the relevant `tests/test_*.py` module. Use synthetic weights for loader and tensor-shape checks. For changes affecting generation quality, run the relevant example with real weights and report which checkpoint you used. The synthetic suite cannot verify output quality.

## Commits and Pull Requests

Use short, imperative subjects with an optional scope, such as `feat: add example workflows` or `test(tests): cover audio conditioning`. Keep each commit focused. Describe the problem, behavior change, and tests run in the pull request. Link related issues and include before-and-after samples for visible changes.
