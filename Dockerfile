# Ubuntu 26.04 LTS
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies and Python 3.14.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.14 \
        python3.14-venv \
        python3.14-dev \
        openjdk-11-jdk \
        g++ \
        cmake \
        make \
        git \
        nano \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment.
RUN python3.14 -m venv /venv

ENV PATH=/venv/bin:$PATH

# Install Python dependencies.
RUN python -m pip install --upgrade pip \
    && python -m pip install aalpy==1.6.2 "numpy>=2"

# Download repo.
RUN git clone \
    https://github.com/bThink-BGU/Papers-2025-MODELS-Automata-Bug-Description.git

# Compile Java files.
RUN javac \
    -d Papers-2025-MODELS-Automata-Bug-Description/rers2019/IndReachabilityRers2019 \
    Papers-2025-MODELS-Automata-Bug-Description/rers2019/IndReachabilityRers2019/DelayWrapper.java

# Compile the benchmarks, each in its own directory.
WORKDIR /Papers-2025-MODELS-Automata-Bug-Description/rers2019/IndReachabilityRers2019
RUN for benchmark in \
        arithmetic/m24 arithmetic/m45 arithmetic/m54 arithmetic/m55 arithmetic/m76 \
        arithmetic/m95 arithmetic/m135 arithmetic/m158 arithmetic/m159 arithmetic/m164 \
        arithmetic/m172 arithmetic/m181 arithmetic/m183 arithmetic/m185 arithmetic/m201 \
        data-structures/m22 data-structures/m27 data-structures/m41 data-structures/m106 \
        data-structures/m131 data-structures/m132 data-structures/m167 data-structures/m173 \
        data-structures/m182 data-structures/m189 data-structures/m196 data-structures/m199; \
    do \
        (cd "$benchmark" && javac "${benchmark##*/}_Reach.java") || exit 1; \
    done

# The paper's code needs Python 3.9 and other versions of the packages, so it gets its own environment.
# Its package stopit needs pkg_resources from setuptools.
ENV UV_PYTHON_INSTALL_DIR=/python
RUN python -m pip install uv \
    && uv venv --python 3.9 /venv-paper \
    && uv pip install --python /venv-paper/bin/python \
        -r /Papers-2025-MODELS-Automata-Bug-Description/requirements.txt "setuptools<81"

# Install the L#-square learner from this checkout.
COPY CMakeLists.txt pyproject.toml README.md /l-sharp-square-algorithm/
COPY cpp /l-sharp-square-algorithm/cpp
COPY src /l-sharp-square-algorithm/src
RUN python -m pip install /l-sharp-square-algorithm

# Add the benchmark scripts to the RERS repository. The paper's main.py is kept as original_main.py.
RUN mv /Papers-2025-MODELS-Automata-Bug-Description/main.py \
    /Papers-2025-MODELS-Automata-Bug-Description/original_main.py
COPY rers_benchmarks/*.py rers_benchmarks/*.java /Papers-2025-MODELS-Automata-Bug-Description/
WORKDIR /Papers-2025-MODELS-Automata-Bug-Description
RUN javac Explorer.java BugExplorer.java Replayer.java

CMD ["/bin/bash"]
