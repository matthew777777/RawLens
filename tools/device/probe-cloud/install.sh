#!/bin/zsh
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Copies the program and the built probe out of the repo and lets macOS start it every half hour. Run again after a new probe build.
set -e
HERE=${0:A:h}; ROOT=${HERE:h:h:h}; HOME_DIR=$HOME/RawLens-prior/probe-cloud; LABEL=com.rawlens.probe-cloud
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
if [[ $1 == remove ]]; then launchctl bootout gui/$UID/$LABEL 2>/dev/null || true; rm -f $PLIST; echo "removed, results stay in $HOME_DIR"; exit; fi
OUT=$ROOT/tools/device/camera-probe/build/outputs/apk
APP=$(ls -t $OUT/debug/camera-probe-debug_*.apk | grep -v samsung | head -1); TEST=$OUT/androidTest/debug/camera-probe-debug-androidTest.apk
[[ -f $APP && -f $TEST ]] || { echo "build :tools:camera-probe:assembleDebug and assembleDebugAndroidTest first"; exit 1; }
mkdir -p $HOME_DIR/apk ${PLIST:h}
cp $APP $HOME_DIR/apk/probe.apk; cp $TEST $HOME_DIR/apk/probe-test.apk; cp $HERE/probe_cloud.py $HOME_DIR/probe_cloud.py; echo ${APP:t} > $HOME_DIR/apk/version.txt
cat > $PLIST <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/usr/bin/caffeinate</string><string>-i</string><string>/usr/bin/python3</string><string>$HOME_DIR/probe_cloud.py</string><string>work</string></array>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string></dict>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>1800</integer>
  <key>ProcessType</key><string>Background</string>
  <key>LowPriorityIO</key><true/>
  <key>StandardOutPath</key><string>/dev/null</string>
  <key>StandardErrorPath</key><string>$HOME_DIR/errors.txt</string>
</dict></plist>
P
plutil -lint $PLIST
launchctl bootout gui/$UID/$LABEL 2>/dev/null || true
launchctl bootstrap gui/$UID $PLIST; echo "installed: ${APP:t}"
