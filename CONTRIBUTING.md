# Contributing to RawLens

Thank you for wanting to help. You don't have to write code: a clear bug report, a test on a phone we don't have, or a translation is just as useful.

## Reporting a problem

Open an issue on [GitHub](https://github.com/matthew777777/RawLens/issues) and tell us:

- your phone model, Android version and RawLens version,
- the lens and mode you used. Settings → Lenses → **Copy lens report** gives the technical details,
- the steps to make it happen again, what you expected and what you got.

A log helps: repeat the problem, then tap **Share latest log** in Settings → Advanced. Read it before you post it, because it contains details about your phone and photos.

## Translating

You need only a text editor. See [Translating RawLens](tools/i18n/README.md).

## Changing the code

Set up the build with the [development guide](docs/DEVELOPMENT.md). Then:

- **Keep each change small.** One pull request, one topic. Say what a user will notice.
- **Try it on a real phone** if you touch the camera, the GPU code or video. Phones differ a lot here, and an emulator proves nothing. Tell us which phone you used.
- **Think about phones that can't do it.** If a feature needs something special from the camera, RawLens must still take a photo when that is missing.
- **Add a test** when the logic can be tested without a phone. Put it in the same folder as the class it tests.
- **Update the documents** when behaviour changes: the [user guide](docs/user-guide/user-guide.md), the [feature list](docs/FEATURES.md) and the [changelog](CHANGELOG.md). If the change affects what data the app stores or sends, update [Privacy](PRIVACY.md) too.

The app is locked to portrait. Buttons and previews turn with the phone, but there is no separate landscape layout.

### Code from other projects

Tell us where it comes from. Check that its licence works with GPL version 3, keep the original copyright lines, and add it to [NOTICE.md](NOTICE.md).

### Please don't commit

- signing keys or passwords,
- paths from your own computer,
- photos, videos or logs with personal details,
- build output and large test results. Put those in `build/` or `output/`, which Git ignores.

Changes you send are published under the project's licence, GPL-3.0-or-later.
