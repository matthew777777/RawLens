# Probe cloud

Runs [RawLens Probe](../camera-probe) on the real phones of Google's Test Lab, a few every day, and keeps what it
finds: which cameras open, which sizes really work, and a lens profile RawLens can import.

## What it does

macOS starts it every half hour, also after a restart. It works only in the last hours of Google's day (midnight to
about 8:40 in Poland), so tests made by hand get the free minutes first. Only the very first phone runs at any hour.

1. It fetches the result of a phone an earlier start left behind.
2. It asks Google how many minutes everybody's tests used today. At 25 of the 30 free minutes it stops. When Google does
   not answer, nothing is started.
3. It tests the next phone for up to five minutes, saves the files and goes back to step 2.

Every step is written to disk before the next one, so a crash or a restart loses nothing. When the camera software of a
phone takes the probe down, a second step on the phone saves what was found and goes on.

A phone that failed gets one more try on another day. Three failures in a row pause everything.

## Use

```
./gradlew :tools:camera-probe:assembleDebug :tools:camera-probe:assembleDebugAndroidTest
tools/device/probe-cloud/install.sh            # also after a new probe build
tools/device/probe-cloud/install.sh remove     # stops it, results stay
python3 ~/RawLens-prior/probe-cloud/probe_cloud.py status
touch ~/RawLens-prior/probe-cloud/pause        # delete the file to go on
echo "until 2026-12-28" > ~/RawLens-prior/probe-cloud/pause   # goes on by itself that day
```

Everything is in `~/RawLens-prior/probe-cloud`: `db/` has one JSON per phone, `index.json` and the profile ZIPs,
`results/` the original files, `log.txt` what happened. `settings.json` there names your
Firebase project and gcloud configuration (`{"project": "...", "configuration": "..."}`) and can change the other values in `SETTINGS`.

## What the answers are worth

Google's phones lie in the dark. Lenses, sizes and hidden cameras that deliver frames are certain; whether a special
sensor mode gives a better picture often stays `UNCONFIRMED` and needs a person with that phone in good light.
Nothing goes into the app by itself.

Tests: `python3 -m unittest test_probe_cloud` in this folder.
