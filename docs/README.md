# Documentation

## Using RawLens

- [User guide](user-guide/user-guide.md): capture photos and videos, and configure the camera.
- [Feature reference](FEATURES.md): available options and their constraints.
- [Burst reconstruction](BURST_RECONSTRUCTION.md): how MFSR v2 and LK-R v2 process captured frames.
- [What's new](../CHANGELOG.md) and [release notes](releases/).
- [Privacy](../PRIVACY.md): what the app does with data and network access.

## Developing RawLens

- [Development guide](DEVELOPMENT.md): build requirements, project structure, tests and releases.
- [Contributing](../CONTRIBUTING.md): checks to make before submitting a change.
- [Current architecture](CURRENT_STATE.md): the capture-to-development pipeline, defaults and supported processing paths.
- [Tools](../tools/README.md): command-line merge tools, shader checks and training scripts.
- [Building for F-Droid](fdroid.md) and [release source code](release-source.md).
- [Translations](../tools/i18n/README.md): working with app strings.

## Research and engineering notes

The documents in these sections record experiments, comparisons and implementation decisions. They are working notes, not necessarily current descriptions of the application. Each note is dated; some document approaches that were tested and rejected. For the current behaviour, use the user guide, feature reference and development guide.

- [Audits](audits/README.md): reviews of individual areas, including colour, metadata and licences.
- [Studies](refactor/README.md): method comparisons, experiments and measurements.
- [Performance tests](performance/README.md): speed and image-quality results, mainly for burst reconstruction.
- [Tone mapping and rendering](rendering/README.md).
- [Device profiles](device-profiles/README.md): notes on specific phones.
