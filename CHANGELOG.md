# Changelog

All notable changes to this project are documented in this file.

## [0.1.2] - 2026-12-15

### Added
- GitHub Actions workflow (`build.yml`) that packages the app with PyAppify on every `v*` tag and attaches installers/archives to the release.

## [0.1.1] - 2026-12-15

### Fixed
- Fork alignment: `pyappify.yml` and `REPO_URL` point at the fork, so installed apps receive updates from the fork's tags.
- CI: SonarQube scan step runs only when `SONAR_TOKEN` is set.

### Changed
- Version bumped to 0.1.1 across `pyproject.toml`, `src/config.py`, `README.md`.