# Public Ubuntu22.04 linux/amd64 manifest45e9ddc6. build.sh verifies the
# preloaded image config SHA before use; no mutable base tag is trusted.
FROM htp-ubuntu-base:22.04-45e9ddc6
LABEL org.opencontainers.image.source="https://github.com/cyang-kth/fmm"
LABEL org.opencontainers.image.revision="19ef34e1f57ff2f2484231aa0d01dfffea986ec1"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    g++ make cmake libgdal-dev gdal-bin libboost-dev libboost-serialization-dev \
    && rm -rf /var/lib/apt/lists/*
COPY . /opt/fmm
# Only disable unused Python bindings; all matching algorithm source is intact.
RUN sed -i '/^add_subdirectory(python)$/d' /opt/fmm/CMakeLists.txt \
    && cmake -S /opt/fmm -B /opt/fmm/build -DCMAKE_INSTALL_PREFIX=/opt/fmm-install \
    && cmake --build /opt/fmm/build --parallel 2 \
    && cmake --install /opt/fmm/build \
    && dpkg-query -W > /opt/fmm-install/dependency_versions.tsv \
    && sha256sum /opt/fmm-install/bin/* /opt/fmm-install/lib/* > /opt/fmm-install/binary_sha256.txt
ENV PATH="/opt/fmm-install/bin:${PATH}"
ENV LD_LIBRARY_PATH="/opt/fmm-install/lib"
ENV OMP_NUM_THREADS="2"
CMD ["stmatch"]
