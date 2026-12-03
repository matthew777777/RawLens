# libjpeg-turbo source mirror

`libjpeg-turbo-3.2.0.tar.gz` is the unmodified upstream release tarball from
https://github.com/libjpeg-turbo/libjpeg-turbo/releases/tag/3.2.0
(SHA-256 `6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e`,
the same hash `app/src/main/cpp/CMakeLists.txt` verifies).

CMake builds from this copy when it is present, so the corresponding source of
every APK builds without downloading. Licence: IJG, BSD-3-Clause and zlib (see
`LICENSE.md` and `README.ijg` inside the tarball and
`app/src/main/assets/licenses/libjpeg-turbo-*`). To bump the version, replace the
tarball, update `LIBJPEG_TURBO_VERSION` and `URL_HASH`, and refresh the bundled
licence files and `index.json`.
