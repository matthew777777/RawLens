# Translating RawLens

The app follows the phone's language. A language exists when its file exists:
`app/src/main/assets/i18n/<language>.json` (`de.json`, `pl.json`, `pt-BR.json`, `zh-Hant.json`).
Anything a file does not translate is shown in English.

## For translators

1. Copy `app/src/main/assets/i18n/en.json` to your language's name.
2. Translate only the text on the **right**. The left side is how the app finds it.
   `"Shutter sound": "Verschlusston"`
3. Keep `{0}`, `{1}`: the app puts a number or name there. You may move them.
   `"{0} of {1} frames selected": "{1} Bilder, davon {0} gewählt"`
4. Write normal sentence case even where the English is in CAPITALS; the app makes capitals itself.
5. Keep short texts short. Buttons over the picture shrink long words, down to about 60 %.
6. Leave names and formats alone: RAW, DNG, HDR+, MFSR, LK-R v2, LK-R Lite v2, ZSL, ETTR, ISO, AgX, OpenDRT.
7. Not sure? Leave the English or an empty `""`. The app then shows English.

Save as UTF-8. `python3 tools/i18n/extract.py --status` shows progress and broken `{0}`s.

## For developers

* New UI text needs nothing special: write the English inline, then run `tools/i18n/extract.py`.
  A file that is new to the UI goes into `files` in `rules.json`. Changing an English text changes
  its key, so its translations have to be moved to the new key.
* Text drawn with `canvas.drawText`, toasts and notifications must call `Localization.text(...)`.
  Every other view is translated as it is shown; `getText()` stays English.
* Layout check without a translation, debug builds: `adb shell setprop debug.rawlens.i18n pseudo`,
  restart the app. Every text becomes about 40 % longer; text without marks is not translatable yet.
