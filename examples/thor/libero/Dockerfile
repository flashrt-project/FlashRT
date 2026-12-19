# Extend FlashRT's LIBERO runtime with the Isaac simulation wrapper and EGL.
FROM flashrt-libero:local
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg     && rm -rf /var/lib/apt/lists/*
RUN /opt/reference/groot-venv/bin/python -m pip install --no-cache-dir --no-deps \
    gymnasium==1.2.2 farama-notifications==0.0.6
ENV MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute \
    LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NO_ALBUMENTATIONS_UPDATE=1
WORKDIR /comparison
ENTRYPOINT ["/opt/reference/groot-venv/bin/python"]
