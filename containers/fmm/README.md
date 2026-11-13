# Isolated official FMM CPU engine

Upstream: https://github.com/cyang-kth/fmm at `19ef34e1f57ff2f2484231aa0d01dfffea986ec1`, Apache2.0. `third_party/fmm` contains unchanged source/build dependencies, CMake/python configuration, README and license; example data/images are omitted. Only the in-image CMake configuration removes `add_subdirectory(python)`, because this adapter uses the original C++ CLI. No algorithm source is modified.

The workspace's running SFT `uv.lock` and `.venv` are unchanged. Docker dependencies are isolated C++ compiler/GDAL/Boost/CMake packages; no host install. Build uses two CPU cores/4GiB and no GPU. Matching will use `--network=none`, explicit mounts and no privileged mode. Package versions, exact image ID and binary SHA are saved per independent build attempt; do not overwrite an existing attempt/image.

Base image is the public Ubuntu22.04 linux/amd64 manifest `sha256:45e9ddc6895604674618a409ca9f73d301da8fdb75fe330e8e9a27b3b219e4ad`, config `sha256:3b0904ac063a56dbfe1cd5496f5bc417ad9897e1e2e12768fa67be06fecf758a`. 4090s's DockerHub DNS lookup failed, so the public OCI manifest/config/layer were downloaded locally, each digest and uncompressed rootfs diffID verified, then packaged as a Docker archive. Archive SHA `d8521e803d1a04f22877d4d5100feedd9919b7309fbd2f332696ef8b68ce1112`; preloaded local tag `htp-ubuntu-base:22.04-45e9ddc6`. The build script validates configSHA before trusting the tag. No raw GPS travels through that download path.

Build after committing:

```sh
bash containers/fmm/build.sh
```

This is preparation, not H1 or an assertion that the published HTP cpath was produced by this version/config. Original HTP README describes cpath/opath but its repository includes no map-matching generator. Prefix/parity features need newly matched views; slicing a full-trip cpath/opath does not establish no-future-leakage.

The pinned source has differing STMATCH defaults: XML vmax80 versus CLI vmax30. The adapter must specify all parameters explicitly, project road/GPS coordinates into the same meter frame, and record candidate count/radius/error/vmax/factor/reverse tolerance. No matcher configuration is validated by merely building the engine. Full coverage, failure handling, road-ID mapping, CRS and actual view re-matching still require checks before formal H1.

Official references: [configuration](https://fmm-wiki.github.io/docs/documentation/configuration/) and [pinned STMATCH source](https://github.com/cyang-kth/fmm/blob/19ef34e1f57ff2f2484231aa0d01dfffea986ec1/src/mm/stmatch/stmatch_algorithm.cpp).
