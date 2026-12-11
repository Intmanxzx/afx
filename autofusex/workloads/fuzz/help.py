"""Scenario-oriented help, keeping the actual command paths stable."""
import argparse


class ScenarioParser(argparse.ArgumentParser):
    def format_help(self):
        return '''usage: afx fuzz COMMAND [OPTIONS]

客户端 · 执行、采集、保存
  run [SEED ...] [--count N] [--dump]      后台测试；--save 保存结果，--no-upload 禁止上传，--dump 开启调试产物
  status                                 查看任务状态
  stop                                   停止当前测试
  resume                                 恢复中断任务
  seed TOKEN [--show-spec]                查看固定 E/F seed 规格
  seed --random-seed N [OPTIONS]          生成固定 A/B seed
  inspect TOKEN [--show-spec]             查看固定 seed 规格
  case TOKEN                               编码 seed-only case
  replay TOKEN [OPTIONS]                  本地重建并执行 seed
  batch --seeds FILE --output FILE        批量本地重放 seed
  diagnose EXPECTED ACTUAL               比较生成轨迹

定向复测 · afx replay SEED [SEED ...]（由 client 队列调度）

云端上报 · 见 afx sync -h 和 afx retest -h

本地查看 · 无需 Torch / CANN / NPU / Node
  afx view RESULTS.sqlite                    浏览器查看可信 SQLite 快照
  afx results snapshot SOURCE DEST       导出可分享的轻量结果快照

维护 · 诊断、索引、恢复
  afx results -h                         列出结果维护命令
  afx doctor --workload fuzz              检查环境和生成器版本

使用 afx fuzz COMMAND -h 查看参数。
完整说明：docs/client/advanced.md
'''
