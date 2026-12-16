# Changelog

All notable changes to this project are documented in this file.

## [0.1.4] - 2026-12-16

### Fixed
- Neighbour chat now recognizes invitation phrasings such as "Got a sec?", "Got a minute?" and "Have a moment?".
- Two-option neighbour goodbye menus select the sole safe option as the chat entry point regardless of wording.

## [0.1.3] - 2026-12-16

### Added
- Spam Chat with Neighbours task with map tracking, nested translation-friendly menu handling, Auto-Dialogue style advance/click fallback for farewell bubbles, configurable round limits and safe stop when Chat is unavailable.

### Fixed
- Daily Bazaar flow stability and background runtime helpers.
- Navigation progress detection no longer counts fixed HUD elements as scene motion on low-texture beaches.
- Map target-name lookup falls back to an expanded ROI when the social panel moves the label.
- Chat and goodbye prompts are matched by universal roots, with pill-grouped OCR for split multiline options.

### Changed
- Version bumped to 0.1.3 across `pyproject.toml`, `src/config.py`, and `README.md`.

## [0.1.2] - 2026-12-15

### Added
- GitHub Actions workflow (`build.yml`) that packages the app with PyAppify on every `v*` tag and attaches installers/archives to the release.

## [0.1.1] - 2026-12-15

### Fixed
- Fork alignment: `pyappify.yml` and `REPO_URL` point at the fork, so installed apps receive updates from the fork's tags.
- CI: SonarQube scan step runs only when `SONAR_TOKEN` is set.

### Changed
- Version bumped to 0.1.1 across `pyproject.toml`, `src/config.py`, `README.md`.