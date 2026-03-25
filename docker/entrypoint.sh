#!/bin/bash
[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
source /root/.bashrc 2>/dev/null || true
exec "$@"
