PY ?= python3
ROS_DISTRO ?= humble
ROS_SETUP ?= /opt/ros/$(ROS_DISTRO)/setup.bash

.PHONY: help all assets urdf mjcf view demo demo-front check clean distclean

help:
	@echo "make all        重新生成 urdf/ 与 mjcf/ (urdf + mjcf)"
	@echo "make assets     下载 O6 官方 URDF / 网格 (vendor 里的 OpenArm 描述已随仓库提供)"
	@echo "make urdf       xacro 展开 OpenArm 双臂 + 安装两只 O6 -> urdf/openarm_o6.urdf"
	@echo "make mjcf       URDF -> MuJoCo 场景 mjcf/openarm_o6.xml"
	@echo "make view       打开 MuJoCo 交互窗口 (home 姿态)"
	@echo "make demo       交互窗口 + 脚本动作 (张手/握拳/抬臂)"
	@echo "make demo-front 无界面渲染, 输出 out/demo_front_*.png 与 gif"
	@echo "make check      无界面自检: 加载模型、打印自由度与 TCP"
	@echo "make clean      删除生成物 urdf/ mjcf/ out/"
	@echo "make distclean  clean + 删除 assets/ 与 vendor/ (需要重新下载)"

all: urdf mjcf

assets:
	$(PY) scripts/fetch_assets.py

urdf:
	bash -c 'source $(ROS_SETUP) && $(PY) scripts/build_urdf.py'

mjcf:
	$(PY) scripts/urdf2mjcf.py

view: mjcf
	$(PY) scripts/sim.py

demo: mjcf
	$(PY) scripts/sim.py --demo

demo-front: mjcf
	$(PY) scripts/demo.py --camera front

check: mjcf
	$(PY) scripts/sim.py --check

clean:
	rm -rf urdf mjcf out

distclean: clean
	rm -rf assets vendor
