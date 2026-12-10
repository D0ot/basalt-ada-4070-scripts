# Basalt-Ada Interactive Dev & Guest GPU Container (`./container`)

面向 **Podman Rootless + NVIDIA GPU (CDI)** 的双容器隔离方案：所有构建缓存、运行时数据、朋友工作区与 SSH 密钥均收敛在 `./container/` 下，并与外层 **12 套 `configs/qwen4-{iq4,gsq,q5}-{256k,512k,1m,dual}.json` 无损预设**保持 1:1 路由对齐。

## 双容器隔离架构

| 容器 | 名称 | 用途 | 挂载与端口 |
| :--- | :--- | :--- | :--- |
| **个人开发容器** | `basalt-ada-dev` | 你自己的交互开发、增量编译、`basalt-serve`（**不开 sshd**） | 项目目录 `:rw`、模型目录 `:ro`；API `127.0.0.1:8080 -> 8080`（回退 `18080`） |
| **独立访客 GPU 容器** | `basalt-ada-guest` | 给远程朋友共享 RTX 4070（**完全隔离你的源码与宿主机脚本**） | `./container/guest-workspace -> /workspace:rw`、模型目录 `:ro`、`./container/ssh -> /etc/basalt-ssh:ro`；SSH `127.0.0.1:2222 -> 2222`（回退 `12222`）；限制 `--memory=48g --pids-limit=512` |

两个容器共享同一个镜像（[Containerfile](./Containerfile)），且均启用 `--network pasta:--no-map-gw` 阻止容器访问宿主机 `127.0.0.1`。

---

## 目录结构

```text
container/
├── Containerfile          # NVIDIA CUDA 13 devel (Ubuntu 24.04) + /opt/basalt-venv + openssh-server
├── .containerignore       # 仅将 Basalt-Ada/requirements.txt 送入构建上下文
├── .gitignore             # 忽略 build-ada/、ccache/、guest-workspace/、runtime/、ssh/
├── dev.sh                 # 宿主机统一管理脚本
├── scripts/
│   ├── basalt-build       # [个人开发容器] CMake/Ninja 增量编译（./container/build-ada）
│   ├── basalt-serve       # [个人开发容器] 路由 12 套 qwen4-*.json 预设（可写缓存落 ./container/runtime/）
│   └── basalt-sshd        # [访客 GPU 容器] 只读密钥、纯公钥认证、限制 PermitOpen 的加固 sshd
├── build-ada/             # [运行后生成] 容器内 Ninja 增量编译目录
├── ccache/                # [运行后生成] 可选 C/C++ 编译缓存
├── runtime/               # [运行后生成] 个人容器可写运行目录（conv_cache{,_gsq,_q5}/profiles/totals/home）
├── guest-workspace/       # [运行后生成] 朋友专属沙箱目录（挂为容器内 /workspace）
└── ssh/                   # [运行后生成] 宿主机预生成 host_keys + authorized_keys（挂进 guest 为 :ro）
```

---

## 一、首次环境准备与镜像构建

```bash
# 1. 宿主机一次性生成 NVIDIA CDI 配置并自检
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
./container/dev.sh check

# 2. 构建共享开发镜像（默认 CUDA_TAG=13.4.3，也可指定 CUDA_TAG=13.2.0）
./container/dev.sh build
```

---

## 二、你自己的交互式开发与增量编译（`basalt-ada-dev`）

```bash
# 启动并进入你的个人开发 Shell（可多终端并发进入）
./container/dev.sh shell
```

容器内常用命令：

```bash
# 首次编译（替换宿主机 Arch glibc 二进制）并跑 GPU 自检
basalt-build --selftest

# 修改 C++/CUDA 源码后增量编译主引擎
basalt-build basalt

# 开启测试并增量编译 iter/v20 核心 parity 校验程序
basalt-build --tests dec_moe_parity dense_tc_parity hc8_parity q6k_vhead_parity route_window_parity

# 启动推理服务（监听 0.0.0.0:8080 -> 宿主机 127.0.0.1:8080 或回退 18080）
basalt-serve iq4 --request-lines        # Coding Agent 默认 256K int8
basalt-serve gsq-512k --request-lines   # GSQ-RCO 512K 未旋转 nvfp4 (7,549 热槽)
basalt-serve gsq-1m --request-lines     # GSQ-RCO 1M 双层流式 (128K 热窗)
basalt-serve gsq-dual --request-lines   # GSQ-RCO 双并发 16 行单拍 DFlash2
```

---

## 三、远程朋友共享 GPU（`basalt-ada-guest` + A→B 反向隧道）

### 1. 在宿主机 A 启动隔离访客容器并授权朋友公钥

```bash
# 添加朋友的 SSH 公钥（即时生效，容器内只读不可篡改）
./container/dev.sh ssh-add-key ~/friend_id_ed25519.pub

# 启动独立访客 GPU 容器（自动预生成持久化 host_keys 并只读挂载）
./container/dev.sh guest-up

# 本机测试登录与 GPU
ssh -p 2222 root@127.0.0.1 nvidia-smi
```

### 2. 在中转服务器 B 配置受限跳板账号（推荐，B 公网零额外端口暴露）

在 **B** 上执行一次：

```bash
# 创建无登录 Shell 的专用跳板账号
sudo useradd -m -s /usr/sbin/nologin gpu-jump
sudo mkdir -p /home/gpu-jump/.ssh
sudo chmod 700 /home/gpu-jump/.ssh
# 把朋友 C 的公钥写入 /home/gpu-jump/.ssh/authorized_keys（chmod 600, chown gpu-jump:gpu-jump）
```

在 **B** 的 `/etc/ssh/sshd_config` 末尾追加（保持默认 `GatewayPorts no`）：

```sshdconfig
Match User gpu-jump
    PasswordAuthentication no
    PubkeyAuthentication yes
    AllowTcpForwarding local
    PermitOpen 127.0.0.1:22220
    AllowAgentForwarding no
    X11Forwarding no
    PermitTTY no
    ForceCommand /bin/false
```

重启 B 的 sshd：`sudo systemctl reload sshd`。

### 3. 宿主机 A 发起反向隧道 & 朋友 C 连接

```bash
# 在宿主机 A 发起反向隧道（用完 Ctrl+C 即刻收回入口）
./container/dev.sh tunnel user@server-b 22220 --run

# 若 B 已开启 GatewayPorts clientspecified 并放行防火墙 22220，也可用直连模式：
# ./container/dev.sh tunnel user@server-b 22220 --public --run
```

朋友 **C** 连接（跳板模式）：

```bash
# 直接进入隔离的 GPU 容器 Shell（落在 /workspace，可见 /mnt/storage/doot/models 只读）
ssh -J gpu-jump@server-b -p 22220 root@127.0.0.1

# 同时把容器内 8080 端口转发到朋友本机 8080
ssh -J gpu-jump@server-b -p 22220 -L 8080:127.0.0.1:8080 root@127.0.0.1
```

### 4. 日常管理与立即收回权限

```bash
./container/dev.sh status                      # 查看 dev 与 guest 两个容器状态
./container/dev.sh guest-logs                  # 实时查看朋友 SSH 登录/断开日志
./container/dev.sh ssh-revoke "friend@laptop"  # 即时吊销指定朋友公钥
./container/dev.sh guest-stop                  # 立即停止访客容器并释放 12 GB 显存
```
