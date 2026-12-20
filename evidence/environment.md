# P057-T001 环境探测记录

- 探测时间（UTC）：2026-12-20T16:34–16:38Z
- 探测者：P057 构建协调员（Muse 子代理，S0 硬门禁）
- 工作区绝对路径：`/home/hatch/workspace/p057-establishment/P057-affinityrepro/`
- 规格冻结核对：`PROJECT_BOOK.md` SHA-256 `527f9c585358a6e9120f4ab6d2f96f14651a91fade11a8a6d225af6daa40fcc7`；`IMPLEMENTATION_PLAN.md` SHA-256 `efeaf6caee61c56ceb93af3b71b72dc78ab3515108c7d80b70665d4be9c54dd6`（与派工简报一致，`sha256sum` 实测）。
- Drive 规格文件夹 `1frrYGf1QCdsUr8NGDLhVGUwTTFvXp0ra` 实查 4/4 文件齐全（PROJECT_BOOK.md/.docx、IMPLEMENTATION_PLAN.md/.docx）。

## 验收命令输出（逐字）

```text
$ python3 --version
Python 3.12.3
$ pip3 --version
pip 24.0 from /usr/lib/python3/dist-packages/pip (python 3.12)
$ git --version
git version 2.43.0
```

## 平台

```text
platform: Linux-7.0.0-58-generic-x86_64-with-glibc2.39
machine: x86_64
uname: Linux htch-runtime 7.0.0-58-generic #1 SMP PREEMPT_DYNAMIC Thu Dec 17 13:49:52 UTC 2026 x86_64
CPU: AMD EPYC 9D25 126-Core Processor（VM 可见 4 核，os.cpu_count()=4）
RAM: 7.8 GiB total（探测时 available 3.1 GiB）
Disk: /home/hatch 150G total / 45G available（70% used）
Python 解释器: /usr/bin/python3（系统）；构建 venv: ~/workspace/p057-establishment/venv
```

系统 Python 预装：numpy 1.26.4、pandas 2.1.4+dfsg、scipy 1.11.4、plotly 5.15.0；无 pytest、无 streamlit（实测 `No module named pytest`）。因此全部构建与测试在独立 venv 中进行，`TMPDIR=~/workspace/p057-establishment/tmp`（持久磁盘，不用 /tmp）。

## 依赖试装与版本冻结（PLAN §1.1：T001 在真实 VM 试装后冻结）

试装命令（venv 内，exit 0）：

```bash
python3 -m venv ~/workspace/p057-establishment/venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install numpy pandas scipy streamlit plotly pytest
```

冻结版本（`pip freeze` 实测，写入 `requirements.lock` 的直接依赖）：

| 包 | 冻结版本 |
|---|---|
| Python | 3.12.3 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| streamlit | 1.68.0 |
| plotly | 7.2.0 |
| pytest | 9.2.0 |

完整传递依赖清单以 T002 生成的 `requirements.lock`（`pip freeze` 全量）为准；本表只冻结直接依赖小版本。注意 pandas 3.x / numpy 2.x 为当前 VM 可装的最新兼容组合，产品代码不得使用已移除的旧 API。

## 浏览器

本机无桌面浏览器参与构建；Streamlit UI 以本机 `127.0.0.1` 服务 + HTTP 冒烟检查验证（T010/T012），截图证据以可复现的页面 HTML/日志替代并在相应 handoff 中注明。Windows 未实测，发布时标记 `WINDOWS_NOT_TESTED`（PLAN §12.2）。

## 模型路线探活（构建路由，非产品运行时依赖）

- WorkBuddy 反代 `/health`（经 3130 隧道）：`{"status":"ok","signed_in":true,...}`，exit 0（2026-12-20T16:36Z）。Sam 的 PC 在线，构建者走反代免费模型优先，Muse 自跑兜底。
- Codex 席位按派工约束保留给 Dark Factory 至 2026-12-21 17:00 GMT，本构建不使用 Codex。
- 产品运行时不依赖任何模型/API（BOOK §4.2、§9.3）。
