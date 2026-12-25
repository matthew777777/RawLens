# RawLens user guide

RawLens is a camera app for people who want to decide how their photos look. It works from the raw data of the sensor, before the phone sharpens, smooths and brightens it. You can save that data for editing, let RawLens turn it into a finished JPEG, or do both with one press.

You don't need to read this from start to end. Read sections 1 to 3 to begin taking photos, and come back for the rest when you need it.

What you see depends on your phone. Every phone gives apps different lenses, sizes and frame rates, so some buttons described here may be missing or greyed out on yours.

To print this guide, open [the HTML version](user-guide.html) in a browser and choose Print, then Save as PDF.

## 1. Your first photo

1. Open RawLens and allow camera access. That is the only permission it needs to start.
2. Tap the thing you want in focus.
3. Press the shutter.
4. Tap the small thumbnail to see the photo.

You start in **AUTO**, where the phone picks the exposure, just like in any camera app. Photos are saved in `DCIM/RawLens` and show up in your gallery.

RawLens asks for other things only when you first need them:

- **Location**, after your first photo. If you say yes, photos remember where they were taken. It is off unless you turn it on.
- **Microphone**, when you first record a video. Without it, videos have no sound.
- **Photo folder**, when you first save a burst with zero shutter lag. Pick `DCIM/RawLens`, so motion data can sit next to your photos.
- **Update checks**, after a few launches, in the version from GitHub. The F-Droid version never asks, because F-Droid does the updating.

### Which file type should I pick?

Tap the format label on the camera screen to change what is saved.

- **JPEG** is a finished photo. Share it right away. Start here.
- **DNG** is the raw file, a digital negative. It looks flat until you edit it in an app such as Lightroom, darktable or RawTherapee, but it gives you the most room to change brightness and colour later.
- **JPEG+DNG** saves both. Choose this if you are not sure; it only costs storage.

Hold the format label to switch between JPEG and **JPEG XL** (JXL). JPEG XL gives better quality at the same size, but many apps can't open it yet.

### Choosing your lenses

Open **Settings → Lenses** to pick which lenses appear above the shutter. Phones often list the same lens several times under different camera numbers, and not all of them work. RawLens groups them and marks the ones it recommends. If a lens won't open, come back here and try another entry for it.

You can also change the order of the lens buttons and give each lens a short name.

## 2. The camera screen

**Modes.** Switch between Photo, Video, Night and Panorama. In Photo, tap the exposure mode to step through the modes described in section 3.

**Lenses.** Tap a number to change lens. Tap the lens you are already using to crop it to a longer view, hold it to see all the crops, or pinch the picture to zoom. A crop trims JPEG and JPEG XL photos. DNG files keep the whole picture, so you can undo the crop later.

**Chips.** ISO, shutter, white balance, focus and EV each have a chip. Tap one and a ruler appears. Move the ruler to set the value yourself, tap **Auto** to give control back to the phone. Hold a white balance, focus or EV chip to do the same without opening the ruler. In PROGRAM, hold the ISO or shutter chip to lock its current value.

**Shutter.** Press for one photo. Hold it for a quick series of separate photos. In video, the same button starts and stops recording.

**Swipes.** A long, quick swipe down opens Settings. A swipe up opens the quick controls. A swipe up on the bottom controls opens the look panel, where you change tone, colour, LUTs and the photo frame.

### Quick controls

The quick panel has three tabs.

- **Merge** turns on MFSR v2, LK-R v2 or HDR+, which combine several shots into one better photo (section 6). Exposure brackets and D-Lighting are here too.
- **Capture** holds the format, timer, light, burst release, ETTR, black and white and frame. **ALL AUTO** puts ISO, shutter, white balance, focus and EV back to automatic.
- **Monitor** holds the things that help you frame and judge a shot: grid, scope, level, exposure overlay, crop and metering.

Many tiles do something more when you hold them. Hold **GRID** to pick another guide, such as a 4×4 grid or the golden spiral. Hold **SCOPE** to change between a histogram and a waveform.

### Focus

Tap your subject to focus on it. The camera then keeps following focus at that spot. Press and hold to lock focus, so it stays put even when you move the phone. If you prefer one tap to focus once and stop, change it in **Settings → Exposure → Focus point**.

With face priority on, RawLens focuses and exposes for the largest face. Your own tap always wins.

For manual focus, tap the focus chip and move the ruler. **Focus peaking** draws thin coloured lines along sharp edges, and the **focus magnifier** shows a 4× close-up. Both are in **Settings → General**. Lenses with fixed focus have no focus ruler.

### Is my photo too bright or too dark?

The screen can fool you, especially in sunlight. These tools don't:

- **Histogram and waveform** show how much of the picture is dark and bright.
- **RAW zebras** draw stripes on areas that are losing detail because they are too bright. **False colour** paints each brightness level in its own colour. Set them in **Settings → General → Exposure overlay**.
- **RAW meter** shows a reading for one spot or for the whole picture while you are in M.

They all read the raw sensor data, so they may not match the finished JPEG exactly. A very small bright spot, such as a distant lamp, can slip through.

## 3. Choosing an exposure mode

| Mode | You decide | RawLens decides | Good for |
|---|---|---|---|
| AUTO | Brighter or darker (EV) | Everything else | Everyday photos, trying a new lens |
| PROGRAM (P) | Priorities and limits | Shutter and ISO, from the raw data | Most photos, once you want more control |
| S | Shutter speed | ISO | Sports, children, flowing water |
| ZSL | Brighter or darker (EV) | Everything else | Moments you can't predict |
| MANUAL (M) | ISO and shutter | Nothing | Tripod, series that must match |

ZSL means zero shutter lag. The camera keeps the last frames in memory, so the photo shows the moment you pressed, not a moment later.

**Night** has its own place on the mode switcher. It measures how still you hold the phone, picks the longest shutter time that should stay sharp, takes several photos and merges them. Hold the phone steady until it finishes. On a tripod it notices the stillness and uses longer times.

### Getting more out of PROGRAM

Move the ISO or shutter ruler to lock that value; RawLens adjusts the other one. If you set both, you are in MANUAL.

To open the full editor, go to **Settings → Exposure**. You can:

- lean towards a **faster shutter** (less motion blur, more noise) or **lower ISO** (cleaner, more risk of blur),
- set the lowest and highest ISO and shutter time it may use,
- choose which part of the picture it measures: centre, average, spot or highlights,
- make every photo a little brighter or darker.

These choices are saved for each lens separately. Some cameras don't let apps control the sensor. On those, PROGRAM falls back to Android's own exposure and the limits are not available.

### Protecting bright skies

**ETTR** ("expose to the right") makes the photo as bright as it can without losing highlights. You get cleaner shadows when you edit the DNG. The camera may hold its exposure once it has found the right value, so if the brightness seems stuck, check whether ETTR is on.

**D-Lighting** is the easier choice for JPEG. It exposes for the bright parts and lifts the shadows afterwards. Pick a strength from Low to Extra high.

### White balance

Tap the WB chip. Pick a preset (Tungsten, Fluorescent, Daylight, Cloudy or Shade), or move the ruler to set the colour temperature in kelvin and correct a green or magenta tint. Hold the chip to go back to automatic.

If automatic colours always look a bit too cold or too warm to you, set your own taste once in **Settings → Exposure → White balance**. **Keep warm light** leaves some of the glow of indoor lamps in the picture instead of turning it neutral.

## 4. How your JPEG looks

A raw file has no fixed look. RawLens has to choose one when it makes a JPEG or JPEG XL, and you can change that choice. None of the settings in this section change your DNG files.

The quickest way is the **look panel**: swipe up on the bottom controls. You see the effect live. Everything else is in **Settings → Photo**.

### Tone mapper

The tone mapper decides how the wide range of brightness in the raw file fits into a normal photo.

- **Sigmoid** is the default. It is neutral and predictable, and works like the one in darktable.
- **AgX** handles strong, bright colours gently. It comes in a Base and a Punchy version.
- **ACES 2.0** gives a film industry look.
- **OpenDRT** has many presets and the most sliders.

If you get lost, use the reset button under the tone mapper's name. Double-tap a slider to reset only that one.

### Other settings worth knowing

| Setting | What it does |
|---|---|
| Local tone mapping | Holds back bright skies and lifts dark areas in the same photo. |
| Clipping protection | Darkens small lamps and bright spots a little, so they keep their shape. Saving takes longer. |
| Adaptive development exposure | Picks the brightness of the finished photo from its content. |
| Demosaic | Turns the sensor's colour pattern into a full picture. **HGF-U** is the default and gives the cleanest detail. **AMaZE** is the classic choice and takes over when your phone can't run HGF-U. |
| Highlight reconstruction | Guesses lost colour in areas that are a little too bright. It can't bring back a completely white sky. |
| False-color suppression | Removes coloured specks from fine patterns such as fabric. |
| Purple defringe | Removes purple edges around dark things against a bright sky. |
| JPEG quality | Higher means larger files. |
| Ultra HDR | Makes bright parts glow on phones with an HDR screen. Needs Android 14. On other screens the photo looks normal. |
| Display P3 | Saves more vivid colours for screens that can show them. |
| Photo LUT | Applies a colour look from a `.cube` file. |

### Black and white

Turn on **B&W** in the quick controls. RawLens then builds the picture directly from the brightness each pixel recorded, which is sharper than removing colour afterwards. **Clean** has half the width and height and less noise. **Detail** keeps the full size. You can also keep a colour DNG of the same shot.

### Frames and info cards

The **FRAME** tile adds a border, or a strip with the camera settings, to saved JPEG and JPEG XL photos. Choose the size, date and location in the look panel under Frame. DNG files never get a frame.

### Noise and sharpness

**Settings → Noise & detail** has two switches for single photos.

- **RAW denoise** removes noise before the photo is developed. The strength is set for you from the noise measured in that photo, and you can turn it down. Remove only colour noise if you like a film-like grain.
- **Capture sharpening** brings back detail lost in the lens. Pick a strength from Low to Sharpest.

Merged photos have their own noise removal and are not affected.

## 5. DNG files and high resolution

### DNG options

You find these in **Settings → DNG files**.

- **Compression** makes files smaller without losing anything. **Lossless JPEG** opens in most editors. **JXL** makes files about half the size, but darktable and many other programs can't open those yet.
- **Embed JPEG preview** adds a small picture, so your gallery shows the photo instead of a black square.
- **Writer** lets you change how the file is written. Leave it alone unless an editor has trouble with your files.

### Developing DNG files again

RawLens can also develop DNG files you already have. Open **Settings → Photo → Develop queue**, import the files, choose a look and export them. The results go to `DCIM/RawLens/Developed`. Your original files are not changed, and the queue is kept if you leave the app.

### 50 MP and 200 MP photos

Many sensors have 50 or 200 million tiny pixels, but normally combine them into 12.5 MP photos. Some phones allow the full size. When RawLens knows how to reach it, an extra lens appears in the lens switcher. Everything else about these photos is in **Settings → Remosaic**.

Full size helps in good light. In the dark, the normal size is cleaner. Files are large, and saving takes longer.

If you prefer less noise to more pixels, **Binning** does the opposite: it halves the width and height of every photo.

## 6. Merging several shots into one

A phone sensor is small, so a single photo has noise. RawLens can take a burst and merge it into one photo with less noise and more detail. Choose a method in the **Merge** tab of the quick controls.

| Method | Strength | Time |
|---|---|---|
| **HDR+** | Cleaner shadows, safest with moving people | Shortest |
| **MFSR v2** | More real detail, from the small shake of your hand | Longer |
| **LK-R v2** | Most control, best for bright lamps and 50 MP lenses | Longest |

Start with HDR+. Try MFSR v2 when the scene is still and you want the finest detail.

A few tips:

- Keep the phone steady, but don't worry about tiny movements. MFSR v2 and LK-R v2 need them.
- More frames mean less noise, but also a longer wait. The default is 16.
- Things that move are left out of the merge, so they can look a bit noisier than the rest.
- You can go on shooting while a merge runs. The gold ring shows roughly how far it is.

The number of frames is set in **Settings → Burst & ZSL**, and the options for each method in **Settings → Multi-frame**.

### HDR+

There is no strength to set. RawLens measures noise and movement in every burst and decides for itself.

### MFSR v2

The round MP button switches between normal size and **2×**, which doubles the width and height. A 12.5 MP sensor then gives 50 MP.

The output setting is best left on **Auto**. It keeps full detail and switches to a safer method where a fine pattern, such as a fence or roof tiles, would turn into a false one. If your phone can't run MFSR v2 for a photo, LK-R v2 takes over.

### LK-R v2

Zoom and size are separate here. Zoom (1×, 1.5× or 2×) decides how much of the scene you see. The MP button decides how many pixels you get.

- **Rebuild blown highlights** gives lamps and bright sky their colour back.
- **Exposure bracketing (HDR)** adds darker frames to the burst when the scene has very bright spots. Set it to Auto for city lights at night. It is off by default.
- **Quad sensor: merge original samples** gives cleaner detail on high-resolution sensors. Leave it on.

Both MFSR v2 and LK-R v2 have a **Lab** with more sliders. You never need it for good results, and a reset button brings back the defaults.

### Merge later

Merging takes time and battery. You can save the burst now and merge it when you are home.

1. In **Settings → Burst & ZSL**, set **Save burst as** to **CRAW + photo**, or to **CRAW only** if you don't want a photo straight away.
2. Take your photos.
3. Later, open **Settings → Burst & ZSL → Merges**.
4. Tap a burst, choose a method and a file type, and start the merge.

You can merge the same burst again with other settings, pick the exact frames to use, or tap **Process all** to work through the whole list. Use **Import** to add bursts from another folder. Keep the burst file until you are happy with the result.

## 7. Zero shutter lag

Choose ZSL as your mode, or turn on **RAW zero shutter lag** in **Settings → Burst & ZSL**. The camera now keeps the last raw frames in memory. When you press the shutter, it uses frames from that moment, or merges them if a merge is on.

Wait for the ZSL label to stop showing that it is warming up. If it says `ZSL N/A`, your phone can't do it with this lens or size, and RawLens takes a normal photo instead.

Three settings help:

- **Frames** goes from 1 to 59. More frames need more memory, and your phone may use fewer than you ask for.
- **Top up with fresh frames** adds new frames after the press when there are too few in memory.
- **Reaction latency compensation** picks frames from slightly before you pressed, to make up for the time your finger needed.

## 8. Panorama

Choose **Panorama** on the mode switcher. It needs the back camera, a gyroscope, a 64-bit phone and about 4 GB of free storage. Turn the flash off.

1. Press the shutter for the first shot. Exposure and focus are now locked.
2. Dots appear around you. Aim at any of them and hold still. The photo is taken for you.
3. Turn the phone, not your arms. The closer the lens stays to one point, the better the parts fit together.
4. Tap **Undo** if a shot went wrong, and **Done** when you have enough. You need at least two.

RawLens joins the shots in the background and saves the result. In **Settings → Multi-frame → Panorama** you can choose how each shot is merged first: HDR+ is faster, MFSR v2 is slower.

## 9. Exposure brackets

Brackets are three photos of the same scene: one normal, one darker and one brighter. You merge them on a computer. Turn on the **HDR** tile in the Merge tab of the quick controls, and choose ±2 or ±4 steps in **Settings → Exposure → HDR & ETTR**. Each photo is saved as its own DNG.

**Two-exposure capture** on the same page is a test feature. It joins a normal and a short exposure into one DNG, to save bright areas. It does not correct movement, so use a tripod.

## 10. Video

Switch to Video and choose between two kinds.

- **Encoded Video** makes a normal MP4 file you can share. Start here.
- **RAW Video** saves the raw data of every frame as a `.craw` file. The files are very large, and you need desktop software to develop them.

Tap the values on the video screen to change frame rate, resolution, codec, shutter and ISO. Exposure starts automatic, even if you used manual settings for photos.

While you record, watch for messages such as `HOT`, `LOW SPACE` or `FRAME DROPS`. If frames are lost, lower the resolution or frame rate, or let the phone cool down.

### Codecs for Encoded Video

| Codec | Use it for |
|---|---|
| **HEVC** | The default. Small files that play almost everywhere. 10-bit leaves more room for colour changes. |
| **H.264** | Old devices and websites that refuse HEVC. |
| **APV** | Editing. Large files that cut smoothly. |
| **CineForm** | Editing. Large `.mov` files, for programs that support it. |

### Picture profiles

- **Rec.709** looks finished straight from the camera.
- **ACES** looks finished too, with softer highlights, like film.
- **S-Log3** looks flat and grey on purpose. Choose it only if you will grade the video. In your editor, set the clip to S-Gamut3.Cine and S-Log3.
- **HLG** is for HDR screens.

If you record S-Log3, import a `.cube` LUT in the look panel to see a normal picture while you film. The file itself stays S-Log3, unless you turn on **Bake LUT into S-Log3 recordings**.

### RAW Video

Leave compression on **CRAW Auto**. It finds the smallest files your phone can still write in time.

- **CRAW Live** is the fastest and **CRAW Dense** the smallest. Both keep every value from the sensor.
- **CRAW Live VL** makes files smaller by rounding away part of the noise. You can't see the difference, but the data is no longer exact.

**Binning** records at half the width and height, for smaller files. **DCT denoise** cleans the video before saving, and this can't be undone, so it is off by default.

### Sound

Turn sound on or off before you record. Encoded Video uses AAC, which works everywhere. Choose uncompressed sound (PCM) if you edit on a computer. Some websites drop PCM sound when you upload.

### Exposure and focus while filming

Under **Locks on record** you can freeze exposure, white balance or focus at the moment you press record. This stops the picture from changing brightness in the middle of a shot.

To move focus smoothly from one subject to another:

1. Focus manually on the first subject and tap **Set A**.
2. Focus on the second and tap **Set B**.
3. While recording, tap a mark to move to it. The move takes 0.5, 1.2, 2.5 or 5 seconds, as you choose.

Hold a mark to replace it. Changing lens clears both marks.

### Stabilization

Encoded Video can be steadied in two ways.

- **Live** works while you record. You get one finished file. The picture is cropped by 8 % on each side, and the preview shows that crop. It needs some free memory; if there isn't enough, the video is recorded without it and a message tells you.
- **After the take** makes a second, steadied file (`_STAB.mp4`) once you stop. You can keep the original as well.

For RAW Video, RawLens writes a `.gcsv` file with the movement of the phone, which the free program Gyroflow can use.

### Saving battery and avoiding interruptions

Tap **PREVIEW SLEEP** to turn the picture off during a long recording. The video and sound carry on. Tap the black screen to wake it.

Turn on **Do Not Disturb while recording** so messages don't pop up over your video. Calls and alarms still come through.

### Where videos go

Videos are saved in `Downloads/RawLens`. In **Settings → Video → Recording folder** you can choose another folder or a USB drive. If you unplug the drive, plug it back in before you record.

## 11. Battery and the viewfinder

RawLens draws the camera picture itself from raw data. That shows you what you will get, but it uses more battery than a normal camera app. If your phone gets warm, look at **Settings → General**:

- **Low power: ISP with the RAW look** lets the phone's own image processor do most of the work and copies your look on top.
- **Lowest power: ISP direct** saves the most, but colours won't match your saved photo.
- **Rest the camera while nothing moves** slows the picture down after five seconds without touch or movement.
- **Pause camera while in Settings** closes the camera while you are changing settings.
- A lower **preview resolution** also helps.

These settings change only what you see on screen, not the photos you save.

## 12. Backing up and moving your settings

There are two kinds of backup, because lens settings belong to one phone model and the rest doesn't.

- **All settings:** go to **Settings → Advanced → Backup & reset** and export a file. Importing it replaces your current settings and restarts the app.
- **Lens profiles:** go to **Settings → Lenses** and choose **Export profiles ZIP**. It holds everything about your lenses: which ones you use, their names and sizes, calibration, exposure limits and special modes. Share it with someone who has the same phone. Importing one replaces all your lens profiles, so export your own first.

### Settings for one lens

Open a lens from **Settings → Lenses** to change its RAW size and format, exposure limits, black and white levels or vignetting correction. If a plain wall looks darker in the middle than in the corners, lower the vignetting correction for that lens.

**Vendor keys** are hidden switches made by the phone maker. They can unlock better modes, and they can also stop a lens from working. Write down what you change. If a lens stops opening, turn the last key off again.

## 13. When something goes wrong

| Problem | What to try |
|---|---|
| A lens won't open | Pick the recommended entry in Settings → Lenses, set RAW size to Auto, and turn off vendor keys you added. |
| The picture is black | If you are recording, tap the screen; the preview may be asleep. In Photo mode, check that you didn't leave M on with a very short shutter time. |
| Brightness doesn't change | Look for M, a locked ISO or shutter, ETTR, or an exposure lock. |
| ZSL never gets ready | Use fewer frames or a smaller RAW size. |
| The saved photo looks different from the screen | Check whether a low-power viewfinder is on. Local tone mapping and denoise can also change the saved photo a little. |
| My gallery shows a black DNG | Turn on Embed JPEG preview in DNGs. It works for new photos only. |
| My editor can't open the DNG | Turn DNG compression off, or use Lossless JPEG instead of JXL. |
| A merged photo has ghosts or odd patterns | Use HDR+, or fewer frames. Reset the Lab if you changed it. |
| Merging fails or is skipped | Close other apps to free memory, or use fewer frames or 1×. |
| Video loses frames | Lower the resolution or frame rate, free some storage and let the phone cool down. |
| Video has no sound | Turn on video sound and allow the microphone in Android's settings. |
| JPEG XL is missing | Your version of the app was built without it. Use JPEG. |

### Asking for help

You can ask in the [Telegram group](https://t.me/RawLensDev) or open an issue on [GitHub](https://github.com/matthew777777/RawLens/issues). Please tell us:

- your phone model and Android version,
- which lens and mode you used,
- what you did, what you expected, and what happened instead.

A log helps a lot. Make the problem happen again, then open **Settings → Advanced** and tap **Share latest log**. If there is no log, check that **Save app logs** is on. Logs contain details about your phone and photos, so have a look before you post one in public.

## 14. Extra modes on the Redmi Note 15 Pro 5G

This phone can do more when it is rooted. Turn on **Redmi sensor modes** in **Settings → Photo → Device-specific RAW** and give RawLens root access. The lens switcher then offers more resolutions, in-sensor zoom and a 14-bit mode with more dynamic range. Your camera settings go back to normal when you leave.

In the 14-bit mode, flash doesn't work and video uses automatic exposure. These modes depend on the exact system version of the phone, and don't work on other models.

## Words used in this guide

- **Bit depth:** how many brightness steps a file can hold. 10-bit has four times as many as 8-bit, so skies stay smooth when you edit.
- **Burst:** several photos taken one right after the other.
- **DNG:** a raw photo file that most photo editors can open.
- **Dynamic range:** the distance between the darkest and brightest detail a camera can record in one photo.
- **EV:** a step of brightness. +1 EV is twice as bright.
- **ISO:** how strongly the sensor signal is amplified. High ISO makes dark scenes visible, but adds noise.
- **ISP:** the part of the phone that turns sensor data into a normal picture.
- **LUT:** a file that changes colours in a fixed way, often to give a film look.
- **RAW:** the data from the sensor before anything is done to it.
- **Shutter time:** how long the sensor collects light. Long times brighten the photo but blur movement.
