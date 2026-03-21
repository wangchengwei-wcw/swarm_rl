# Welcome to Swarm-Interception！
首先系统是**ubuntu22.04，isaac lab4.50，ROS2humble**
# 1.第一步安装ubuntu22.04
教程如下：
```
https://www.bilibili.com/video/BV1Cc41127B9/?spm_id_from=333.337.search-card.all.click&vd_source=ab91ad8b781b309917e3e7c162e2e67d
```
# 2.第二步安装ROS2humble
教程如下：
```
https://www.bilibili.com/video/BV14p4y1j7wE/?spm_id_from=333.337.search-card.all.click&vd_source=ab91ad8b781b309917e3e7c162e2e67d
```
# 3.第三步安装isaac lab
进入官方的说明文档
```
https://isaac-sim.github.io/IsaacLab/v2.1.0/source/setup/installation/pip_installation.html
```
进入local installation下的pip installation

<img width="306" height="429" alt="image" src="https://github.com/user-attachments/assets/e4352252-e2e5-4664-adc0-f0895d6b5911" />

之后按照文档的流程安装isaac sim与isaac lab
```
python3.10 -m venv env_isaaclab
source env_isaaclab/bin/activate
pip install --upgrade pip
pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com
```
检查isaac sim是否安装成功：
```
isaacsim 									  			# Check that the simulator runs as expected
```
```
isaacsim isaacsim.exp.full.kit 				# It’s also possible to run with a specific experience file
```
安装isaac lab
```
git clone https://github.com/isaac-sim/IsaacLab.git
```
```
sudo apt install cmake build-essential
```
cd到刚才创建得Isaac lab目录下，然后执行
```
./isaaclab.sh --install
```
检查isaac lab是否安装成功
```
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py
```
## 2.第四步下载swarm_interception
```
git clone https://github.com/wangchengwei-wcw/swarm_rl.git
```
克隆子仓库内容
```
git submodule init
```
```
git submodule update
```
**attention!** 
必须进入工作目录下， cd进入 /home/wcw/swarm_rl/envs/lib/IsaacLab，运行isaaclab.sh该脚本，目的是安装该项目自带的isaac lab，之前从官网下载的isaac lab可以删掉。
```
./isaaclab.sh --install
```
将skrl更换为魔改的skrl
```
pip install -e /home/wcw/swarm_rl/reinforcement_learning/lib
```
## 3.训练你自己的agent
确保source了ros2
```
source /opt/ros/humble/setup.zsh # or setup.bash
```
如果你想要训练自己的ai，那么需要先激活虚拟环境
```
source env_isaaclab/bin/activate
```
之后进入到目录中去
```
cd ~/swarm_interception/reinforcement_learning/skrl
```
```
python3 train.py --task swarm_interception --num_envs 500 --algorithm IPPO --headless
```
回放刚才训练的内容
```
python3 play.py --task swarm_interception --algorithm IPPO --checkpoint /home/wcw/swarm_rl/reinforcement_learning/skrl/outputs/skrl/swarm_interception/flowline/2025-09-01_13-18-03/model_1000.pt
```
打开tensorboard，可以查看训练曲线
```
python -m tensorboard.main --logdir outputs/skrl/swarm_interception/flowline/
```

# Also you can use docker to boot our program
需要安装docker的desktop版或Engine版，并且还需要安装nvidia-container-toolkit
docker的安装教程可见文档
```
https://docs.docker.top/get-started/get-docker/index.htm
```

安装nvidia-container-toolkit：
```
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```
然后
```
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
最后检查你是否安装成功了，如果成功会显示显卡型号等信息
```
sudo docker run --rm --gpus all ubuntu nvidia-smi
```

最后使用docker安装swarm_rl 

## 第一步：登录 NVIDIA NGC（只需做一次）
```
docker login nvcr.io
# 用户名填：$oauthtoken
# 密码填：你的 NGC API Key（从 https://ngc.nvidia.com 获取）
```
## 第二步：构建 IsaacLab 基础镜像（只需做一次，耗时很长，需要下载 Isaac Sim）
```
cd /home/wcw/swarm_rl/envs/lib/IsaacLab/docker
docker compose --env-file .env.base --profile base build
docker compose --env-file .env.base --env-file .env.ros2 --profile ros2 build
```
这会构建出 isaac-lab-ros2:latest，是你项目镜像的基础。
如果下载很慢，可以加入环境变量设置一下代理。
## 第三步：构建项目镜像
```
cd /home/wcw/swarm_rl
docker compose build
```
## 第四步：启动容器并进入
```
cd /home/wcw/swarm_rl
docker compose run --rm swarm-rl bash				# 临时创建一个容器并进入，带上rm会在用后删除
docker compose run swarm-rl bash
```
## 第五步：容器内运行训练
```
# entrypoint 已自动 source ROS2，直接运行：
python3 reinforcement_learning/skrl/train.py --task Swarm-Interception --num_envs 1000 --algorithm IPPO --headless
```
