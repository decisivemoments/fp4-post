# Inspire Terminal 实验环境操作指南

## 安装和连接

Inspire Terminal 可以在 Windows、macOS 或 Linux 的终端中使用，需要 Node.js 22+ 和 npm。在安装包所在目录执行以下命令。全局安装可能需要管理员权限或 `sudo`。

```sh
npm install -g ./inspire-desktop-1.0.0.tgz
inspire-desktop config
inspire-desktop --instance "你的实例名"
```

配置时输入 SSH 主机、用户名和密码。默认主机为 `10.176.34.110`，默认用户名为 `public`。首次连接时核对 SSH 主机指纹。密码保存在系统钥匙串中。系统钥匙串不可用时，每次连接都会提示输入密码。

## 选择空间和实例

配置会保存默认空间名，初始值为「分布式训练空间」。用 `inspire-desktop config --workspace "空间名"` 修改默认空间。启动时传入 `--workspace` 只覆盖本次使用的空间，配置中的默认值会保留。Windows 的配置文件为 `%APPDATA%\inspire-desktop\config.json`，默认空间对应字段 `workspace`。

每次启动都要用 `--instance NAME` 指定实例。以下命令分别在默认空间和「CPU资源空间」中查找 `test` 实例。

```sh
inspire-desktop --instance test
inspire-desktop --instance test --workspace "CPU资源空间"
```

指定空间内找不到实例时，程序会退出并显示「实例不存在：实例名（空间：空间名）」。连接不到 SSH 主机时，会提示「连接不到 用户@IP，也许你没开学校VPN？」。

连接期间会显示查找实例、检查运行状态、等待启动和创建终端等阶段。等待实例启动时，每 10 秒显示一次进度，超过 180 秒会提示查看排队和启动状态。启智重新要求验证时，在原有 VNC 桌面完成登录，再启动终端。

## 上传和下载文件

进入实例 Bash 后，可以照常运行终端命令。传文件时，在 Bash 提示符开头输入 `inspire-cp`。

```sh
inspire-cp upload "./local results/config.yaml" work/config.yaml
inspire-cp download work/results.zip ./
inspire-cp -r download work/results ./
inspire-cp -r upload ./results work/backup
```

- 本地端和实例端都支持相对路径和绝对路径。相对本地路径以启动客户端时的目录为准，实例相对路径以当前 Bash 的 `pwd` 为准。带空格的路径用引号包住。
- 目标是已有目录时，在目录内沿用源名称。用 `-r` 递归复制目录，目标不存在时以目标路径命名。已有同名目录会合并，目标独有文件会保留，同名文件默认覆盖。空目录会一并复制。
- 单文件上限为 1 GiB（1,073,741,824 字节），一个目录可以包含多个文件。传输会跟随源符号链接，遇到循环链接会报错。目录传输拒绝写入目标树中的符号链接。
- 文件传输复用当前 SSH 连接，无需在接入机保存中转文件。

## 传输取消和资源限制

目录传输遇到冲突或中断时会停止并报告路径，已经完成的文件会保留。正在写入的文件会存入目标目录内的临时文件，校验成功后才替换正式文件。传输中按 `Ctrl+C` 可以取消并回到实例提示符。连续 90 秒没有传输进展时，传输会退出并清理临时文件。

接入机全局最多同时运行 128 项传输。超出后按到达顺序排队并显示等待信息，排队最长 15 分钟。每个 Python 传输 worker 的虚拟地址空间上限为 512 MiB，该限制在浏览器查找结束后生效。分块缓冲为 48 KiB。

## 退出和会话清理

退出终端、关闭客户端或 SSH 异常断开后，接入机会删除该次连接创建的 Jupyter 终端。客户端每 10 秒发送一次心跳来维持会话。心跳失联超过 45 秒会触发清理。Jupyter 清理接口调用会重试三次，接口不可达时会记录清理失败警告。

本机网络有时会中断，长时间训练、评测队列和大文件下载都要在服务器内部的 tmux 会话中启动。本机 tmux 用于保持和切换连接。远端操作见 [长时间实验在服务器内部启动](inspire_ppu_workspace.md#长时间实验在服务器内部启动)。
