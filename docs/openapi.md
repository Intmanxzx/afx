# OpenAPI 接口

服务端使用 FastAPI + Uvicorn，公开提供 GET /openapi.json，无需 token，直接返回
OpenAPI 3.1 JSON，不套用业务接口的 data envelope。

curl -fsS http://127.0.0.1:8100/openapi.json -o openapi.json

启动命令：

afx server --data DIR serve --host 127.0.0.1 --port 8100

路由、路径和查询参数、请求模型及鉴权依赖在实际 FastAPI 接口中声明；OpenAPI
由框架自动生成，不再维护第二份路径清单。新增接口时使用同一注册方式和 Pydantic
模型即可自动更新文档。注册入口在 autofusex/server/server.py，请求模型在
api_models.py。业务函数继续负责数据库状态、租约和幂等性等校验。

错误仍使用平台 envelope 和原有 HTTP 状态码，参数校验错误返回 400。
公开读取可以不带 token；写操作需要 Bearer token，管理员操作检查 admin 角色。
未知扩展请求字段保留，未提供的可选字段不注入业务请求，避免改变幂等哈希。

响应 envelope 已建模；data 中的数据库投影及配置、运行快照等扩展对象仍是开放结构。
自动生成不意味着框架能推断未声明的业务语义。交互式文档页和 Agent 执行流程未启用。

开发验证：安装项目和 test extra 后运行 pytest tests/platform；测试对实际 HTTP
入口、鉴权、参数校验、幂等行为和 OpenAPI 标准及路由覆盖进行检查。

修复闭环的筛选、处理标签、跨后端关联与存量重建语义见 [issues.md](server/issues.md)。

### 复测计划与分批领取

POST /api/retest-plans 接受三种来源之一。发现页全选使用 filters（支持 q、results、selected_backends、chips），单独勾选使用 cases，重新设置已有批次使用 previous_batch。服务端冻结用例成员，返回 plan_id 和 count。未提交的计划可在一小时后回收。

POST /api/retests 要求 plan_id、request_key 和 backends，支持 exclude 排除全选后取消勾选的用例。tasks 是首批生成的任务数。后续领取在同一批次推进游标。GET /api/retests 支持 limit 和 before（上页最后一条的 record_id），记录中 processed/cases 表示已处理的快照成员数和成员总数，tasks/running 表示已生成任务数和其中待完成的任务数。取消批次会停止游标并撤销未完成任务。批次与问题轮次的任务详情均支持 page 和 limit。

服务端每页保存 128 个用例 ID。任务补充水位按最近五分钟同权限范围、芯片、后端和用例来源的领取请求计算，每台机器仅计最近一次请求的 limit。低于两轮领取容量时，向四轮容量补充，目标最多 4096 个任务；单次写事务最多展开 256 个用例，多后端和重复执行会影响任务数。缺少领取历史时以一次 20 个任务估算首批。
