# Documentation

## I use RawLens

- [User guide](user-guide/user-guide.md): how to take photos and videos, from the first shot to the advanced settings.
- [Feature list](FEATURES.md): every option in one place, with its limits.
- [How burst merging works](BURST_RECONSTRUCTION.md): what MFSR v2 and LK-R v2 do with your photos.
- [What's new](../CHANGELOG.md) and [release notes](releases/).
- [Privacy](../PRIVACY.md): what the app does with your data.

## I want to change the code

- [Development guide](DEVELOPMENT.md): build, find your way around, test, release.
- [Contributing](../CONTRIBUTING.md): what to check before you send a change.
- [How the app is put together](CURRENT_STATE.md): which parts do what, and which choices are the default.
- [Tools](../tools/README.md): command-line versions of the merges, shader checks, training scripts.
- [Building for F-Droid](fdroid.md) and [source code for releases](release-source.md).
- [Translating the app](../tools/i18n/README.md).

## I want to know why it works this way

These are working notes. They are dated, they can be long and technical, and they describe the code as it was on that day. Some describe ideas that failed, so nobody has to try them again. When a note disagrees with the guides above, trust the guides.

- [Audits](audits/README.md): one area checked at a time, such as colour, metadata or licences.
- [Studies](refactor/README.md): how a method was chosen, what was compared, what was measured.
- [Speed and quality tests](performance/README.md), mostly of the burst merges.
- [Tone mapping and rendering](rendering/README.md).
- [Notes on single phones](device-profiles/README.md).
