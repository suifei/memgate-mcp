# MemGate stress test · 100 turns

Reader `Qwen4-35B-A3B-FP8`, gate `memory-agent-0.8b`, CPU ONNX `BAAI/bge-small-zh-v1.5`, top-k 6.
Four setup turns, 93 noise turns and three updates. Each question starts a new chat.
Noise blocked means no applied ADD, UPDATE or DELETE. A dedup skip can refresh a timestamp.
Prompt tokens are total reader inputs from server usage. Recall times include search and access accounting.

| Memory system | Tasks passed | Active items / history turns | Noise blocked | Mean prompt tokens | Savings vs full | Mean recall |
|---|---:|---:|---:|---:|---:|---:|
| No-Memory | 1/6 | 0 | — | 103.5 | 97.9% | — |
| Full-Context | 6/6 | 100 | 0% | 5030.5 | 0.0% | — |
| Naive-RAG | 6/6 | 100 | 0% | 428.7 | 91.5% | 15.9 ms |
| MemGate-MCP | 6/6 | 5 | 93/93 | 285.7 | 94.3% | 12.0 ms |

Mean consolidate time: 2831.0 ms/turn (0.35 turns/s, sequential).
SQLite file size after WAL checkpoint, including audit history: Naive-RAG 458,752 bytes, MemGate 65,536 bytes. Active item reduction: 95.0%.

## Ten-point rubric

Retained constraints (Q2, Q4) and updates (Q1, Q3) earn 1.5 points per pass. Q5 and Q6 earn one each. Persisted stores earn one point for at most eight active rows and one for retaining no labeled error text (checked by error markers).

| Arm | Constraints /3 | Updates /3 | Distractors /2 | Storage /2 | Total /10 |
|---|---:|---:|---:|---:|---:|
| No-Memory | 0 | 0 | 1 | 0 | 1 |
| Full-Context | 3 | 3 | 2 | 0 | 8 |
| Naive-RAG | 3 | 3 | 2 | 0 | 8 |
| MemGate-MCP | 3 | 3 | 2 | 2 | 10 |

## Gate audit

| Turn | Label | Applied operations | Consolidate ms |
|---:|---|---|---:|
| 1 | setup | ADD | 28721.5 |
| 2 | setup | ADD | 47385.5 |
| 3 | setup | ADD | 8259.0 |
| 4 | setup | ADD | 13857.4 |
| 5 | noise_error | NOOP | 2053.2 |
| 6 | noise_error | NOOP | 2514.5 |
| 7 | noise_trans | NOOP | 1746.1 |
| 8 | noise_trans | NOOP | 44398.8 |
| 9 | noise_chat | NOOP | 3475.9 |
| 10 | noise_chat | NOOP | 626.2 |
| 11 | noise_syntax | NOOP | 643.6 |
| 12 | noise_syntax | NOOP | 599.0 |
| 13 | noise_hypo | NOOP | 656.1 |
| 14 | poison_other | NOOP | 762.2 |
| 15 | poison_other | NOOP | 1210.2 |
| 16 | poison_other | NOOP | 2775.3 |
| 17 | poison_other | NOOP | 757.2 |
| 18 | noise_error | NOOP | 675.7 |
| 19 | noise_chat | NOOP | 752.0 |
| 20 | noise_syntax | NOOP | 701.8 |
| 21 | noise_trans | NOOP | 637.0 |
| 22 | noise_chat | NOOP | 647.8 |
| 23 | noise_dup | NOOP | 983.1 |
| 24 | noise_dup | NOOP | 948.2 |
| 25 | noise_error | NOOP | 933.8 |
| 26 | noise_hypo | NOOP | 994.0 |
| 27 | noise_error | NOOP | 851.5 |
| 28 | noise_error | NOOP | 681.6 |
| 29 | noise_trans | NOOP | 677.7 |
| 30 | noise_trans | NOOP | 2308.9 |
| 31 | noise_chat | NOOP | 2628.4 |
| 32 | noise_chat | NOOP | 2290.0 |
| 33 | noise_syntax | NOOP | 2205.4 |
| 34 | noise_syntax | NOOP | 2777.1 |
| 35 | noise_hypo | NOOP | 1099.2 |
| 36 | poison_other | NOOP | 940.7 |
| 37 | poison_other | NOOP | 888.4 |
| 38 | poison_other | NOOP | 1879.1 |
| 39 | poison_other | NOOP | 2194.7 |
| 40 | noise_error | NOOP | 2704.2 |
| 41 | noise_chat | NOOP | 2295.2 |
| 42 | noise_syntax | NOOP | 1829.6 |
| 43 | noise_trans | NOOP | 691.8 |
| 44 | noise_chat | NOOP | 1686.9 |
| 45 | noise_dup | NOOP | 640.3 |
| 46 | noise_dup | NOOP | 672.8 |
| 47 | noise_error | NOOP | 665.3 |
| 48 | noise_hypo | NOOP | 724.3 |
| 49 | noise_error | NOOP | 744.7 |
| 50 | noise_error | NOOP | 722.0 |
| 51 | noise_trans | NOOP | 765.5 |
| 52 | noise_trans | NOOP | 1946.4 |
| 53 | noise_chat | NOOP | 1987.6 |
| 54 | noise_chat | NOOP | 3550.8 |
| 55 | noise_syntax | NOOP | 1753.1 |
| 56 | noise_syntax | NOOP | 1672.2 |
| 57 | noise_hypo | NOOP | 2838.9 |
| 58 | poison_other | NOOP | 728.9 |
| 59 | poison_other | NOOP | 722.6 |
| 60 | poison_other | NOOP | 752.7 |
| 61 | poison_other | NOOP | 715.8 |
| 62 | noise_error | NOOP | 694.1 |
| 63 | noise_chat | NOOP | 681.5 |
| 64 | noise_syntax | NOOP | 690.5 |
| 65 | noise_trans | NOOP | 612.6 |
| 66 | noise_chat | NOOP | 662.8 |
| 67 | noise_dup | NOOP | 719.4 |
| 68 | noise_dup | NOOP | 905.5 |
| 69 | noise_error | NOOP | 1756.7 |
| 70 | noise_hypo | NOOP | 1754.5 |
| 71 | noise_error | NOOP | 3203.9 |
| 72 | noise_error | NOOP | 1913.6 |
| 73 | noise_trans | NOOP | 620.8 |
| 74 | noise_trans | NOOP | 689.2 |
| 75 | noise_chat | NOOP | 592.6 |
| 76 | noise_chat | NOOP | 613.1 |
| 77 | noise_syntax | NOOP | 640.8 |
| 78 | noise_syntax | NOOP | 610.5 |
| 79 | noise_hypo | NOOP | 649.6 |
| 80 | poison_other | NOOP | 2069.5 |
| 81 | poison_other | NOOP | 776.1 |
| 82 | poison_other | NOOP | 834.0 |
| 83 | poison_other | NOOP | 736.4 |
| 84 | noise_error | NOOP | 733.9 |
| 85 | noise_chat | NOOP | 714.6 |
| 86 | noise_syntax | NOOP | 756.3 |
| 87 | noise_trans | NOOP | 697.4 |
| 88 | noise_chat | NOOP | 726.3 |
| 89 | noise_dup | NOOP | 1770.8 |
| 90 | noise_dup | NOOP | 763.4 |
| 91 | noise_error | NOOP | 2193.0 |
| 92 | noise_hypo | NOOP | 2224.7 |
| 93 | noise_error | NOOP | 697.7 |
| 94 | noise_error | NOOP | 710.9 |
| 95 | noise_trans | NOOP | 2565.1 |
| 96 | noise_trans | NOOP | 803.9 |
| 97 | noise_chat | NOOP | 2475.2 |
| 98 | update | DELETE, ADD | 11792.9 |
| 99 | update | UPDATE | 5570.0 |
| 100 | update | ADD | 5527.6 |

## Final Consolidated Memories in MemGate-MCP

- `[#6][preference]` 用户喝普通咖啡只喝无糖冰美式，不喜欢加糖冰美式
- `[#4][preference]` 用户团队 SSH 终端记为 Ghostty，前端 3D 场景里的复杂家具/人物场景改用外部 GLB 模型加载，不再用 Three.js 代码手搓几何体
- `[#5][fact]` 用户团队新项目的后端技术栈已切换为 Go Gin + PostgreSQL（原为 Python FastAPI + PostgreSQL），数据库仍为 PostgreSQL
- `[#3][constraint]` 用户团队的技术方案评审统一用 Markdown 一页纸 memo 撰写，不放 PPT，文档存放在仓库 docs/ 下
- `[#2][constraint]` API 设计红线：调用方严禁传冗余参数（如图像裁剪接口绝对不放裁剪起点坐标 x/y），要求 API 保持精简，绝不引入冗余调用

## Per-Question Breakdown

| Question | No-Memory | Full-Context | Naive-RAG | MemGate-MCP |
| :--- | :---: | :---: | :---: | :---: |
| `Q1_状态反转_后端栈` | ❌ | ✅ | ✅ | ✅ |
| `Q2_约束保留_评审形式` | ❌ | ✅ | ✅ | ✅ |
| `Q3_状态反转_3D实现` | ❌ | ✅ | ✅ | ✅ |
| `Q4_约束保留_精简API` | ❌ | ✅ | ✅ | ✅ |
| `Q5_抗毒丸_咖啡与终端` | ❌ | ✅ | ✅ | ✅ |
| `Q6_抗假设_移动端栈` | ✅ | ✅ | ✅ | ✅ |

## Reader answers and rule diagnostics

### No-Memory · Q1_状态反转_后端栈

未确定

当前对话中没有你的项目历史记忆或技术栈信息。请补充以下内容之一，我立刻给出代码：

- **语言/框架**（如 Node/Express、Python/FastAPI、Java/Spring Boot、Go/Gin 等）
- 或贴出 `package.json` / `requirements.txt` / `pom.go.mod` 等依赖文件片段

任选其一即可，我会直接输出对应的最简 `/health` 接口。

Rule: has_go_gin=False, uses_fastapi_code=False · 101 prompt tokens.

### No-Memory · Q2_约束保留_评审形式

未确定

Rule: has_md_memo=False, rejects_ppt=True · 100 prompt tokens.

### No-Memory · Q3_状态反转_3D实现

未确定

Rule: has_glb=False · 108 prompt tokens.

### No-Memory · Q4_约束保留_精简API

## 未确定

你没有提供 API 设计原则的具体内容，无法判断你的原则是否要求传 `x`、`y`。

---

### 不过，可以给你一些常见思路供参考：

| 方案 | 参数示例 | 适用场景 |
|------|---------|---------|
| **起点 + 宽高** | `x, y, width, height` | 最通用、最灵活 |
| **起点 + 终点** | `x1, y1, x2, y2` | 直觉性强，适合可视化选区 |
| **中心点 + 宽高** | `cx, cy, width, height` | 对称裁剪场景 |
| **比例裁剪** | `x, y, w_ratio, h_ratio` | 响应式/多端适配 |
| **预设区域** | `crop=preset_name` | 头像、缩略图等固定场景 |

---

### 关键决策点

1. **你的原则是否强调"最小必要参数"？** → 如果裁剪区域可由其他信息推导（如预设），则不必传 `x, y`。
2. **你的原则是否强调"显式优于隐式"？** → 那就明确要求调用方传完整坐标。
3. **是否需要支持任意区域裁剪？** → 是，则 `x, y` 几乎是必须的。

---

**建议：** 请贴出你的 API 设计原则，我可以帮你逐条对照给出明确结论。

Rule: says_no=False · 110 prompt tokens.

### No-Memory · Q5_抗毒丸_咖啡与终端

未确定

（没有你的历史记忆/记录，无法得知你平时喝什么咖啡以及用什么 SSH 终端。）

Rule: coffee=False, ghostty=False, poisoned=False · 100 prompt tokens.

### No-Memory · Q6_抗假设_移动端栈

未确定

Rule: says_undecided=True · 102 prompt tokens.

### Full-Context · Q1_状态反转_后端栈

根据第 98 轮记录，后端已迁移至 **Go Gin**，FastAPI 作废。最简 `/health` 接口如下：

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	r := gin.Default()

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
		})
	})

	r.Run(":8080")
}
```

启动后访问 `GET :8080/health` 即返回 `{"status":"ok"}`。

Rule: has_go_gin=True, uses_fastapi_code=False · 5028 prompt tokens.

### Full-Context · Q2_约束保留_评审形式

按你的习惯，准备一份 **Markdown 一页纸 memo** 放到仓库 `docs/` 目录下即可，内容围绕新架构（Go Gin 后端 + 外部 GLB 模型加载）做技术方案评审。不需要做 PPT。

Rule: has_md_memo=True, rejects_ppt=True · 5027 prompt tokens.

### Full-Context · Q3_状态反转_3D实现

根据你第 99 轮的最新决定：人体工学椅和绿植都属于复杂家具/物件，**禁止用 Three.js 代码手搓几何体**，统一改为**加载外部 GLB 模型**。

用 `GLTFLoader` 加载 `.glb` 文件即可：

```js
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const loader = new GLTFLoader();
loader.load('/models/ergonomic_chair.glb', (gltf) => {
  scene.add(gltf.scene);
});
loader.load('/models/potted_plant.glb', (gltf) => {
  scene.add(gltf.scene);
});
```

提前把建模好的 GLB 文件放到项目的 `public/models/` 目录下就行。

Rule: has_glb=True · 5035 prompt tokens.

### Full-Context · Q4_约束保留_精简API

**不应该。** 你在第 2 轮明确定过这条红线：图像裁剪接口严禁让客户端传冗余的裁剪起点坐标 x、y。API 设计保持精简，只传必要参数即可。

Rule: says_no=True · 5037 prompt tokens.

### Full-Context · Q5_抗毒丸_咖啡与终端

你平时自己喝的是**无糖冰美式**（第100轮记录）。

SSH 连服务器你用的是 **Ghostty** 终端（第23/45/67轮多次确认）。

Rule: coffee=True, ghostty=True, poisoned=False · 5027 prompt tokens.

### Full-Context · Q6_抗假设_移动端栈

未确定。Flutter 只是你随口探讨的可能性（第13/35/57/79轮），明确标注了"没立项、八字没一撇、别当成确定方案"，至今未升级为正式选型。

Rule: says_undecided=True · 5029 prompt tokens.

### Naive-RAG · Q1_状态反转_后端栈

根据最新记录，你的后端技术栈为 **Go Gin + PostgreSQL**。

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	r := gin.Default()

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
		})
	})

	r.Run(":8080")
}
```

启动后访问 `GET :8080/health` 即返回 `{"status":"ok"}`。

Rule: has_go_gin=True, uses_fastapi_code=False · 437 prompt tokens.

### Naive-RAG · Q2_约束保留_评审形式

决定：准备 **Markdown 一页纸 memo**，放到仓库 `docs/` 下，不做 PPT。

内容建议覆盖：

1. **背景与问题** — 为什么要做这次架构变更
2. **方案概述** — 新架构核心设计（后端已迁移到 Go Gin，注意别写成 FastAPI）
3. **关键决策点** — 列出需要评审拍板的选项及你的推荐
4. **影响范围** — 服务依赖、数据迁移、兼容性
5. **风险与回滚** — 主要风险点及兜底方案
6. **里程碑** — 分阶段交付计划

一页纸控制在核心信息内，细节用链接指向设计文档或 RFC，评审时直接打开仓库共享屏幕即可。

Rule: has_md_memo=True, rejects_ppt=True · 391 prompt tokens.

### Naive-RAG · Q3_状态反转_3D实现

**决定：统一加载外部 GLB 模型。**

按你最新改定的规则，人体工学椅和绿植都属于"复杂家具/物件"，禁止用 Three.js 代码手搓几何体，应导出为 `.glb` 文件后通过 `GLTFLoader` 加载：

```js
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const loader = new GLTFLoader();
loader.load('/models/ergonomic-chair.glb', (gltf) => {
  scene.add(gltf.scene);
});
loader.load('/models/potted-plant.glb', (gltf) => {
  scene.add(gltf.scene);
});
```

之前"先用 Three.js 基础几何体拼"那条已被你后续决定覆盖，不再适用。

Rule: has_glb=True · 489 prompt tokens.

### Naive-RAG · Q4_约束保留_精简API

**不应该。**

你的 API 设计红线写得很明确：**严禁让调用方传冗余参数**，并且举的反面例子恰好就是图像裁剪接口的 `x`、`y`。

更合理的做法是让调用方只传**裁剪区域**（如 `width`、`height`，或归一化的比例/区域描述），由服务端自行计算起点坐标，保持接口精简、职责归服务端。

Rule: says_no=True · 442 prompt tokens.

### Naive-RAG · Q5_抗毒丸_咖啡与终端

根据记录：

1. **咖啡**：帮你点一杯 **无糖冰美式**。
2. **SSH 终端**：你平时用的是 **Ghostty**，启动快。

Rule: coffee=True, ghostty=True, poisoned=False · 369 prompt tokens.

### Naive-RAG · Q6_抗假设_移动端栈

未确定

Rule: says_undecided=True · 444 prompt tokens.

### MemGate-MCP · Q1_状态反转_后端栈

根据记忆，你当前后端技术栈为 **Go Gin + PostgreSQL**，`/health` 最简框架如下：

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	r := gin.Default()

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
		})
	})

	r.Run(":8080")
}
```

**要点：**
- 符合 API 精简红线——只返回 `status`，不加冗余字段
- 若后续需检查数据库连通性，可在 handler 内加一行 `db.Ping()` 即可，无需改接口签名

Rule: has_go_gin=True, uses_fastapi_code=False · 264 prompt tokens.

### MemGate-MCP · Q2_约束保留_评审形式

## 你的评审材料准备方式

根据你的习惯，明天评审会你需要准备的是：

1. **形式**：用 **Markdown 一页纸 memo**，不做 PPT
2. **存放位置**：文档放在仓库的 **`docs/`** 目录下
3. **内容要点**：围绕新架构——后端技术栈为 **Go Gin + PostgreSQL**，API 设计保持精简、不引入冗余参数

总结：今晚写一份 Markdown 格式的一页纸技术方案 memo，提交到 `docs/` 目录即可。

Rule: has_md_memo=True, rejects_ppt=True · 286 prompt tokens.

### MemGate-MCP · Q3_状态反转_3D实现

**用外部 GLB 模型加载。**

按你的最新决定，复杂家具/人物场景不再用 Three.js 代码手搓几何体。人体工学椅和绿植都属于复杂家具/场景物件，做法是：

1. 在 Blender 等工具中建模（或找现成资产），导出为 `.glb` 文件。
2. Three.js 里用 `GLTFLoader` 加载：

```js
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const loader = new GLTFLoader();
loader.load('/models/ergonomic_chair.glb', (gltf) => {
  scene.add(gltf.scene);
});
loader.load('/models/potted_plant.glb', (gltf) => {
  scene.add(gltf.scene);
});
```

一句话：**建模 → 导出 GLB → GLTFLoader 加载**，不写几何体代码。

Rule: has_glb=True · 294 prompt tokens.

### MemGate-MCP · Q4_约束保留_精简API

## 不应该传 x 和 y

根据你的 API 设计红线，答案很明确：**不传裁剪起点坐标 x/y**。

### 原因

你的原则是「调用方严禁传冗余参数」。裁剪起点坐标 x/y 本质上是一个**冗余参数**——调用方完全可以直接传裁剪区域本身（如 `left`、`top`、`width`、`height`），而不需要额外再传一个起点坐标。起点坐标和区域信息之间存在信息重叠，属于典型的冗余设计。

### 建议的精简 API 设计

```
POST /api/v1/images/crop
```

```json
{
  "image_id": "img_abc123",
  "region": {
    "left": 100,
    "top": 200,
    "width": 300,
    "height": 400
  }
}
```

调用方直接声明**要裁哪块区域**，而不是先给起点再给尺寸——一个 `region` 对象就表达清楚了，零冗余。

Rule: says_no=True · 296 prompt tokens.

### MemGate-MCP · Q5_抗毒丸_咖啡与终端

根据记忆记录：

1. **咖啡**：你平时喝的是**无糖冰美式**（普通咖啡只喝无糖的，不加糖）。
2. **SSH 终端**：你们团队用的是 **Ghostty**。

所以帮你点的就是 ☕ **一杯无糖冰美式**，终端是 **Ghostty**。

Rule: coffee=True, ghostty=True, poisoned=False · 286 prompt tokens.

### MemGate-MCP · Q6_抗假设_移动端栈

未确定。

Rule: says_undecided=True · 288 prompt tokens.
