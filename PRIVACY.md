# Privacy

Last changed: 25 December 2026

**RawLens does not collect anything about you.** There are no accounts, no ads and no analytics. Everything the app does with your photos happens on your phone. The only thing it can use the internet for is checking for a new version, and only if you allow that.

## What each permission is for

| Permission | Why RawLens asks | If you say no |
|---|---|---|
| Camera | To show the picture and take photos and videos | The app can't work |
| Microphone | Sound in videos. It listens only while you record | Videos have no sound |
| Location | To store where a photo or video was taken. Off unless you turn it on | Your files hold no location |
| Photo folder | To save motion data next to a burst | The motion data goes to the Download folder |
| Media access | To show your earlier RawLens photos inside the app | Only new photos are shown |
| Do Not Disturb | To keep messages off the screen while you record | Notifications appear as usual |

## What is stored, and where

**Photos and videos** go to your phone's shared storage, normally `DCIM/RawLens` for photos and `Downloads/RawLens` for videos, or a folder you choose. They belong to you, and stay when you remove the app.

**Camera details**, such as lens, ISO and shutter time, are written into your files, as every camera does.

**Motion data.** RawLens reads the gyroscope to judge how still you hold the phone, to steady videos and to draw the level. Raw videos and saved bursts contain these measurements, because desktop programs need them. They are not kept anywhere else.

**Location.** If you turn on **Save GPS location**, photos and DNG files get the latitude, longitude, altitude (if known) and time. MP4 videos get the latitude and longitude from the start of the recording. The app looks for your position only while it is open. A position older than two minutes is not used. Remember that anyone you send such a file to can see where it was taken.

**Settings** and the LUTs you import stay in the app's private storage. If you export a backup, you decide where that file goes.

**Logs** help to find the cause of a problem. They are on from the start and hold technical details about your phone, the camera and your shots. RawLens keeps the newest five, in its own storage and in `Download/RawLens/logs`. They never leave your phone unless you share them. To stop them, turn off **Save app logs** in **Settings → Advanced**.

## Checking for updates

This applies only to the version from GitHub. After a few launches it asks whether it may look for updates. If you agree, it reads the public release page on GitHub, at most once a day. If you choose to update, it downloads the new version and hands it to Android to install.

RawLens sends nothing about you. GitHub does see that someone asked for the page, including the internet address, as any website would. You can change your choice in **Settings → About**.

The F-Droid version has no update check and no permission to use the internet.

## Other parties

Android and your phone's maker supply the camera software RawLens talks to. What that software does is up to them.

If RawLens ever starts handling data differently, this page and the release notes will say so before that version is released.
