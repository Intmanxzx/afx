# Baize Torch 导入开发

来源名为 `baize`，当前转换器版本为 1。

## 已实现的基础入口

`afx case scan-baize DIRECTORY --report report.json` 静态扫描目录，将原始文件、
提取后的模型工厂以及批次报告保存到客户端数据目录的 `baize/` 下。
扫描不导入或执行原始 Python。网页“导入与整网”支持多个 Python 文件及目录
选择、拖拽上传，使用相同提取器。上传接口需要可写身份，资产按用户隔离。

原始字节和生成代码各自使用 SHA-256 寻址；文件路径保存在来源记录中。
相同代码但环境变量不同的记录有不同的 specification_sha256。此摘要是提取
规格身份，不代表 Torch 图语义等价，也不代表完整的执行变体身份。

提取只识别显式 `framework='pytorch'` 的单次顶层 run_af 调用，反向收集模型、
输入和配置依赖。复杂控制流、依赖缺失、输入原地修改、环境动态修改均报告
不支持。原脚本的日志检查和融合节点断言尚未转换，提取成功不表示原测试通过。

执行端 `workloads.baize.materialize.capture` 可把提取工厂导出为 Torch export
产物，并收集 ATen 算子、输入形状、步长和 dtype。支持显式数据及静态/动态
输入样本，随机输入按 seed 复现。每个 shape 单独导出，尚未建立跨 shape 的
符号约束图，不能把这些产物当成已经验证的动态编译用例。

## 尚待接通

- 通用用例身份与 NNSmith seed 解耦，统一存储、执行队列和上传协议。
- 中心资产索引、异步物化任务、客户端下载与版本校验。
- 环境配置分类与独立进程应用；当前仅提取记录，不自动应用。
- Baize 执行结果接入问题发现、候选包验证及回归。
- 用例库来源筛选、批量领取、上传批次管理及 ZIP 导入。
- 动态约束、原脚本断言、多个 run_af 调用及循环输入规则。

这些基础入口尚未构成可发布的完整 Baize 工作流。

## 本轮验证

基于 master `93c6e9b`，在 npussh mlir 加载项目运行时后执行导入、原有源码
任务和 OpenAPI 测试，共 17 项通过。服务器测试使用临时目录中的 SQLite
3.50.4（启用 FTS5），避免远端默认 SQLite 缺少 trigram 分词器。

真实用例 `TorinoC12_Inductor_Concat/tc_af_inductor_concat_canfuse_0044.py`
提取后导出得到 aten.cat.default 与 aten.slice.Tensor，在设备租约保护下
完成 CPU/NPU eager 比较，输出 shape 为 (4, 8, 20)。此结果不代表 Autofuse
编译验证，也不代表整批用例执行覆盖。
