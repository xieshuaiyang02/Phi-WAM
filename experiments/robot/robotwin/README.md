# RoboTwin environment status

The Φ-WAM policy adapter, training pipeline, and benchmark evaluation for RoboTwin are not part of
the current release. This directory is retained for development only.

For simulator preparation, use a separate Python 3.10 environment and follow the official
[RoboTwin 2.0 installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html):

```bash
conda create -n robotwin python=3.10 -y
conda activate robotwin

git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
bash scripts/_install.sh
bash scripts/_download_assets.sh
vulkaninfo
```

These commands only prepare and validate the simulator environment. They do not install a Φ-WAM
policy or provide RoboTwin training or evaluation support.
