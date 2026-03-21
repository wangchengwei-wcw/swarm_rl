# Base image: Isaac Lab with ROS2 Humble
# Build this first: cd envs/lib/IsaacLab/docker && docker compose --profile ros2 build
FROM isaac-lab-ros2:latest

ARG SWARM_RL_PATH=/home/wcw/swarm_rl
ENV SWARM_RL_PATH=/home/wcw/swarm_rl

# Install setuptools first (provides pkg_resources needed by some legacy packages like flatdict)
# Then install isaaclab core deps that are missing from the base image
RUN /workspace/isaaclab/_isaac_sim/python.sh -m pip install --no-cache-dir --no-build-isolation flatdict==4.0.1

# Install project-specific dependencies (IsaacLab image already has torch, numpy, gymnasium, etc.)
COPY requirements_docker.txt /tmp/
RUN /workspace/isaaclab/_isaac_sim/python.sh -m pip install --no-cache-dir -r /tmp/requirements_docker.txt && \
    rm /tmp/requirements_docker.txt

# Copy project code (submodules should be checked out on host first)
COPY . ${SWARM_RL_PATH}

# Set PYTHONPATH for project modules (IsaacLab already installed by base image via isaaclab.sh --install)
# isaaclab core is added via source path (editable install pulls too many deps)
ENV PYTHONPATH="/opt/ros/humble/lib/python3.10/site-packages:\
/opt/ros/humble/local/lib/python3.10/dist-packages:\
/workspace/isaaclab/source/isaaclab:\
${SWARM_RL_PATH}:\
${SWARM_RL_PATH}/reinforcement_learning/lib/skrl"

# Register project paths in Isaac Sim's site-packages so they survive AppLauncher's sys.path reset
RUN SITE=/workspace/isaaclab/_isaac_sim/kit/python/lib/python3.10/site-packages && \
    printf '/home/wcw/swarm_rl\n/home/wcw/swarm_rl/reinforcement_learning/lib/skrl\n/workspace/isaaclab/source/isaaclab\n' \
    > ${SITE}/swarm_rl.pth && \
    printf 'import sys\nfor p in ["/home/wcw/swarm_rl", "/home/wcw/swarm_rl/reinforcement_learning/lib/skrl", "/workspace/isaaclab/source/isaaclab"]:\n    if p not in sys.path:\n        sys.path.insert(0, p)\n' \
    > ${SITE}/sitecustomize.py

# Override python3/python/pip with wrapper scripts that inject project paths before python.sh runs
RUN printf '#!/bin/bash\nexport PYTHONPATH="/home/wcw/swarm_rl:/home/wcw/swarm_rl/reinforcement_learning/lib/skrl:/workspace/isaaclab/source/isaaclab:${PYTHONPATH}"\nexec /workspace/isaaclab/_isaac_sim/python.sh "$@"\n' > /usr/local/bin/python3 && \
    chmod +x /usr/local/bin/python3 && \
    cp /usr/local/bin/python3 /usr/local/bin/python && \
    printf '#!/bin/bash\nexport PYTHONPATH="/home/wcw/swarm_rl:/home/wcw/swarm_rl/reinforcement_learning/lib/skrl:/workspace/isaaclab/source/isaaclab:${PYTHONPATH}"\nexec /workspace/isaaclab/_isaac_sim/python.sh -m pip "$@"\n' > /usr/local/bin/pip3 && \
    chmod +x /usr/local/bin/pip3 && \
    cp /usr/local/bin/pip3 /usr/local/bin/pip


# Install vim for in-container editing
RUN apt-get update && apt-get install -y --no-install-recommends vim && rm -rf /var/lib/apt/lists/*

ENV ACCEPT_EULA=Y

WORKDIR ${SWARM_RL_PATH}

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
