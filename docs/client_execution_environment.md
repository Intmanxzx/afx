# 客户端执行环境

### 执行环境的唯一来源

普通 fuzz、本地 replay、验证、回归及平台复测统一读取 manager.sqlite 中登记的执行环境。
首次启动尚未登记时捕获启动环境；以后启动及探测不再合并 daemon 的 Python、CANN 或搜索路径。
历史 run 保留当时的环境快照。

切换部署前记录原运行状态及 fuzz/retest 开关，停止执行进程、daemon 和 supervisor，然后调用：

    afx env replace-local /absolute/environment.json --data-dir /absolute/client-home

省略文件时直接捕获运行 `afx` 的 Python 解释器和当前 shell 导出的受管理环境变量：

    afx env replace-local --data-dir /absolute/client-home

输入 JSON/YAML 只包含 python（绝对可执行路径）和 env（完整的受管理环境变量映射）。
env 必须提供 PATH，并按需提供 ASCEND_HOME_PATH、ASCEND_OPP_PATH、LD_LIBRARY_PATH、
PYTHONPATH 及工具链变量。省略的旧受管理变量不会再从 daemon 环境继承。

替换会清除旧 manifest 字段、返回新的环境修订号，并事务清除 execution_facts 缓存。
存在客户端锁、执行进程或进行中的升级时返回 environment_in_use，原注册保持不变。
机器身份、平台关联、历史、上传进度和工作负载配置保留。完成后启动并核验，再恢复原开关。

云端 AFX 软件升级保留登记的执行 Python/CANN；worker 加载当前 AFX 安装的代码。
升级与回滚均清除环境探测缓存，不隐式替换 Python/CANN。
